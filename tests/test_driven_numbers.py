"""The generic set's driven numbers (core/SBI/generic_set.py): a recording's response read at the tones of its drive.

WHAT THESE LOCK DOWN
    * Known answers: a linear filter of known transfer function gives its gain and phase at the tone, and its harmonics
      their floor; a quadratic nonlinearity gives its second harmonic's gain and phase; a tone locked to the drive
      beside a distant one reads a coherence of 1, and an unlocked neighbour inside the band shares it, 1 / (1 + a^2).
    * The flags: a multiple at or past the Nyquist limit, a component of no amplitude, a component of another kind and
      a spontaneous recording read 0, with every number they mark 0; two regressors closer than 1/T leave the later one
      out of the fit, its flag down, every number finite; a constant response reads every flag 0, every number finite.
      A response or a drive with a frame that is not finite reads a row of NaN, the drive whether or not it holds a
      tone.
    * Each number equals an independent float64 computation of its definition (numpy.linalg.lstsq on the design
      matrices, numpy's FFT of the residual), on random tones, one or two, on one entry point or two, beside a
      component of another kind, in noise, at 1,000 and 10,000 frames, on the processor and on the card.
    * Properties: two tones are read in order of frequency whatever order they are given in, two at one frequency in
      order of entry point; a batch gives what its rows give one at a time, bit for bit, on the processor and on the
      card; float32 recordings read as float64 ones within each number's tolerance; on the card the numbers read
      nothing back to the processor.

The card's tests are marked for the card. Nothing here writes a file.
"""
import math

import numpy as np
import pytest
import torch

from core.SBI import generic_set
from core.SBI import statistic_sets as sets

ON_THE_CARD = pytest.param("cuda", marks=pytest.mark.gpu)
NAN = math.nan

# The definitions, restated for the references.
FLOOR = 1e-6          # the response's amplitude floor, and the drive's least amplitude, each a share of the spread
BAND = 2              # the coherence's band, in bins of 1/T on each side of the tone
SLACK = 1e-9          # a bin's share within which a tie at one bin, or at the band's edge, is taken as met
MULTIPLES = (1, 2, 3)
# The fit's order: every tone's fundamental first, then every tone's second multiple, then its third.
ORDER = tuple((c, k) for k in MULTIPLES for c in (0, 1))


def _names():
    names = []
    for c in (1, 2):
        for k in MULTIPLES:
            names += [f"tone{c}_gain_{k}f", f"tone{c}_phase_cos_{k}f", f"tone{c}_phase_sin_{k}f",
                      f"tone{c}_present_{k}f"]
        names.append(f"tone{c}_coherence")
    return tuple(names)


NAMES = _names()
FLAGS = tuple(name for name in NAMES if "_present_" in name)


def _named(row):
    return dict(zip(NAMES, row))


def _bits(t):
    """A float32 tensor's bits, so that NaN compares equal to the same NaN."""
    return t.detach().cpu().contiguous().view(torch.int32)


def _tones(*tones):
    """A row's tones, (2, 2): each (frequency, entry point), NaN where there is none."""
    out = np.full((2, 2), NAN)
    for i, (f, e) in enumerate(tones):
        out[i] = (f, e)
    return out


def _inputs(responses, dt, drives=None, tones=None, device="cpu", dtype=torch.float64):
    """A SetInput of a batch: responses (rows, frames), drives (rows, entries, frames), tones (rows, 2, 2)."""
    r = torch.as_tensor(np.atleast_2d(np.asarray(responses, dtype=np.float64))).to(device=device, dtype=dtype)
    drive = None if drives is None else torch.as_tensor(np.asarray(drives, dtype=np.float64)).to(device=device,
                                                                                                dtype=dtype)
    held = None if tones is None else torch.as_tensor(np.asarray(tones, dtype=np.float64)).to(device=device)
    return sets.SetInput(r, dt, drive=drive, tones=held)


def _driven(responses, dt, drives=None, tones=None, device="cpu", dtype=torch.float64):
    """The driven numbers of a batch, as a float64 numpy array."""
    inputs = _inputs(responses, dt, drives, tones, device, dtype)
    out = generic_set.driven_numbers(inputs)
    assert out.dtype == torch.float32 and out.device == inputs.traces.device
    assert out.shape == (inputs.traces.shape[0], len(NAMES))
    return out.cpu().double().numpy()


# ── the reference ───────────────────────────────────────────────────────────────────────────────────────────────────
def _apart(nu, kept, n):
    """Whether a regressor at nu cycles a frame lies at least a bin, 1/n, from 0, from its own mirror about the Nyquist
    limit and from each of the frequencies `kept` and their mirrors."""
    gap = 1 - SLACK
    if nu * n < gap or (1 - 2 * nu) * n < gap:
        return False
    return all(abs(nu - mu) * n >= gap and (1 - nu - mu) * n >= gap for mu in kept)


def _fit(y, columns):
    """The least-squares coefficients of y on a constant and the columns, by numpy.linalg.lstsq, and the fit."""
    design = np.column_stack([np.ones(y.size), *columns]) if columns else np.ones((y.size, 1))
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    return coefficients, design @ coefficients


def _reference(r, dt, drive, tones):
    """The 26 driven numbers of one recording, from their definitions, in float64: r (frames,), drive (entries, frames)
    or None, tones (2, 2) or None."""
    out = dict.fromkeys(NAMES, 0.0)
    if drive is None or tones is None:
        return out
    n = r.size
    t = np.arange(n) * dt
    nyquist = 1 / (2 * dt)
    listed = [(float(f), int(e)) for f, e in tones
              if np.isfinite(f) and f > 0 and np.isfinite(e) and e == int(e) and 0 <= e < drive.shape[0]]
    listed.sort()   # in order of frequency, two at one frequency in order of entry point
    spread = r.std()
    # each tone's drive: its entry point's track fitted on a constant and the fundamentals of the tones on it
    amplitude, phase = [], []
    for f, e in listed:
        track = drive[e]
        on_it, columns, kept = [], [], []
        for g, other in listed:
            if other == e and g < nyquist and _apart(g * dt, kept, n):
                kept.append(g * dt)
                on_it.append(g)
                columns += [np.cos(2 * np.pi * g * t), np.sin(2 * np.pi * g * t)]
        coefficients = _fit(track, columns)[0]
        if f in on_it:
            i = on_it.index(f)
            a, b = coefficients[1 + 2 * i], coefficients[2 + 2 * i]
        else:
            a = b = 0.0
        m = math.hypot(a, b)
        amplitude.append(m if m > FLOOR * math.sqrt(np.mean(track * track)) else 0.0)
        phase.append(math.atan2(a, b))
    # the response: a constant and every present multiple, in the fit's order, each at least a bin from the rest
    present, columns, kept = [], [], []
    for c, k in ORDER:
        if c >= len(listed) or amplitude[c] == 0 or not k * listed[c][0] < nyquist or spread == 0:
            continue
        nu = k * listed[c][0] * dt
        if _apart(nu, kept, n):
            kept.append(nu)
            present.append((c, k))
            columns += [np.cos(2 * np.pi * nu * np.arange(n)), np.sin(2 * np.pi * nu * np.arange(n))]
    coefficients, fitted = _fit(r, columns)
    spectrum = np.fft.fft(r - fitted)
    for (c, k), i in zip(present, range(len(present))):
        a, b = coefficients[1 + 2 * i], coefficients[2 + 2 * i]
        m = math.hypot(a, b)
        tone = f"tone{c + 1}"
        out[f"{tone}_gain_{k}f"] = math.log(max(m, FLOOR * spread)) - math.log(amplitude[c])
        out[f"{tone}_phase_cos_{k}f"] = math.cos(math.atan2(a, b) - k * phase[c])
        out[f"{tone}_phase_sin_{k}f"] = math.sin(math.atan2(a, b) - k * phase[c])
        out[f"{tone}_present_{k}f"] = 1.0
        if k == 1:
            power = m * m / 2
            ft = listed[c][0] * dt * n
            bins = [q for q in range(1, (n + 1) // 2) if abs(q - ft) <= BAND + SLACK]
            rest = sum(2 * abs(spectrum[q]) ** 2 / n ** 2 for q in bins)
            out[f"{tone}_coherence"] = power / (power + rest) if power + rest > 0 else 0.0
    return out


# ── recordings ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _ou(n, a, rng):
    """A stationary AR(1) recording: x[t] = a x[t-1] + e[t]."""
    import scipy.signal
    e = rng.standard_normal(n)
    e[0] /= math.sqrt(1 - a * a)
    return scipy.signal.lfilter([1.0], [1.0, -a], e)


def _triangle(t, f):
    """A triangular wave of unit amplitude at f."""
    return 2 / np.pi * np.arcsin(np.sin(2 * np.pi * f * t))


def _random_case(n, dt, rng, kind):
    """One driven recording of `kind`: its response (frames,), its drive (2, frames) and its tones (2, 2). Each tone's
    frequency log-uniform from 2.26 to 226 Hz, its amplitude log-uniform; the response the drive filtered with a random
    gain and phase at each tone, harmonics at random amplitudes and phases, and noise."""
    t = np.arange(n) * dt
    drive = np.zeros((2, n))
    response = 0.3 * _ou(n, 0.9, rng) + rng.normal(0.0, 2.0)
    tones = []
    count = {"one": 1, "two on one": 2, "two on two": 2, "beside another kind": 1, "spontaneous": 0}[kind]
    for i in range(count):
        f = math.exp(rng.uniform(math.log(2.26), math.log(226.0)))
        entry = i if kind == "two on two" else 0
        amp, phi = math.exp(rng.uniform(math.log(0.1), math.log(10.0))), rng.uniform(0, 2 * np.pi)
        drive[entry] += amp * np.sin(2 * np.pi * f * t + phi) + rng.normal(0.0, 0.5)
        for k in MULTIPLES:
            gain, shift = math.exp(rng.uniform(-3.0, 1.0)) / k, rng.uniform(0, 2 * np.pi)
            response += gain * amp * np.sin(2 * np.pi * k * f * t + k * phi + shift)
        tones.append((f, entry))
    if kind == "beside another kind":
        drive[0] += 0.7 * _triangle(t, math.exp(rng.uniform(math.log(2.26), math.log(226.0))))
    return response, drive, _tones(*tones)


# ── known answers ───────────────────────────────────────────────────────────────────────────────────────────────────
def test_a_linear_filter_reads_its_gain_and_phase_at_the_tone():
    """A drive A sin(2 pi f t + 0.4) at f = 31.64 Hz, 10,000 frames at 1 ms, through H(f) = 1 / (1 + i f / 50), the
    response and the drive each on an offset of its own: the gain at the tone is log |H| and its phase's cosine and sine
    those of arg H, within 1e-4; all three multiples present; the harmonics' gains at the floor, a millionth of the
    response's spread over the drive's amplitude; the second tone absent."""
    n, dt, f, amp = 10_000, 1e-3, 31.64, 2.5
    t = np.arange(n) * dt
    h = 1 / (1 + 1j * f / 50)
    drive = amp * np.sin(2 * np.pi * f * t + 0.4) + 0.2
    response = amp * abs(h) * np.sin(2 * np.pi * f * t + 0.4 + np.angle(h)) + 1.5
    got = _named(_driven(response, dt, drive[None, None], _tones((f, 0))[None])[0])
    assert abs(got["tone1_gain_1f"] - math.log(abs(h))) <= 1e-4, got["tone1_gain_1f"]
    assert abs(got["tone1_phase_cos_1f"] - math.cos(np.angle(h))) <= 1e-4, got["tone1_phase_cos_1f"]
    assert abs(got["tone1_phase_sin_1f"] - math.sin(np.angle(h))) <= 1e-4, got["tone1_phase_sin_1f"]
    assert [got[f"tone1_present_{k}f"] for k in MULTIPLES] == [1.0, 1.0, 1.0]
    floor = math.log(FLOOR * response.std()) - math.log(amp)
    for k in (2, 3):
        assert abs(got[f"tone1_gain_{k}f"] - floor) <= 1e-4, (k, got[f"tone1_gain_{k}f"], floor)
    assert 0.999 < got["tone1_coherence"] <= 1.0
    assert all(got[name] == 0.0 for name in NAMES if name.startswith("tone2_"))


def test_a_quadratic_nonlinearity_reads_its_second_harmonic():
    """r = d + a d^2 for a drive d = A sin(2 pi f t + 0.7): the second multiple's gain is log(a A / 2) and its phase
    less twice the drive's reads a cosine of 0 and a sine of -1, within 1e-4; the fundamental's gain is 0 and its phase
    0."""
    n, dt, f, amp, a = 10_000, 1e-3, 31.64, 1.3, 0.3
    d = amp * np.sin(2 * np.pi * f * np.arange(n) * dt + 0.7)
    got = _named(_driven(d + a * d * d, dt, d[None, None], _tones((f, 0))[None])[0])
    assert abs(got["tone1_gain_2f"] - math.log(a * amp / 2)) <= 1e-4, got["tone1_gain_2f"]
    assert abs(got["tone1_phase_cos_2f"]) <= 1e-4 and abs(got["tone1_phase_sin_2f"] + 1) <= 1e-4, got
    assert abs(got["tone1_gain_1f"]) <= 1e-4 and abs(got["tone1_phase_cos_1f"] - 1) <= 1e-4, got
    assert abs(got["tone1_phase_sin_1f"]) <= 1e-4, got


def test_a_multiple_at_or_past_the_nyquist_limit_reads_zero_with_its_flag_down():
    """At 1 ms the Nyquist limit is 500 Hz. A tone at 200 Hz: its third multiple, 600 Hz, lies past it, its flag 0 and
    its numbers 0, its second, 400 Hz, below it, its flag 1. A tone at 250 Hz: its second multiple lies at the limit,
    its flag 0, as is its third's."""
    n, dt = 10_000, 1e-3
    t = np.arange(n) * dt
    rng = np.random.default_rng(3)
    for f, flags in ((200.0, [1.0, 1.0, 0.0]), (250.0, [1.0, 0.0, 0.0])):
        drive = np.sin(2 * np.pi * f * t)
        response = 0.7 * np.sin(2 * np.pi * f * t + 0.3) + 0.2 * np.sin(4 * np.pi * f * t) + 0.1 * rng.standard_normal(n)
        got = _named(_driven(response, dt, drive[None, None], _tones((f, 0))[None])[0])
        assert [got[f"tone1_present_{k}f"] for k in MULTIPLES] == flags, (f, got)
        for k, flag in zip(MULTIPLES, flags):
            marked = [got[f"tone1_{what}_{k}f"] for what in ("gain", "phase_cos", "phase_sin")]
            assert (flag == 0.0) == all(value == 0.0 for value in marked), (f, k, marked)
        assert abs(got["tone1_gain_1f"] - math.log(0.7)) <= 0.01, (f, got["tone1_gain_1f"])


def test_a_locked_tone_beside_a_distant_one_reads_a_coherence_of_one():
    """A tone at 31.6 Hz, 10 s at 1 ms (a whole number of its cycles), the response that tone and another at 90 Hz,
    which the drive does not hold: the band about the tone holds none of the residual's power, and the coherence is 1
    within 1e-6."""
    n, dt, f = 10_000, 1e-3, 31.6
    t = np.arange(n) * dt
    response = np.sin(2 * np.pi * f * t) + np.sin(2 * np.pi * 90.0 * t)
    got = _named(_driven(response, dt, np.sin(2 * np.pi * f * t)[None, None], _tones((f, 0))[None])[0])
    assert abs(got["tone1_coherence"] - 1.0) <= 1e-6, got["tone1_coherence"]


def test_an_unlocked_neighbour_inside_the_band_shares_the_coherence():
    """The response a tone at f and, one bin above it, a neighbour of amplitude a that the drive does not hold: the
    fit takes the tone, power 1/2, and the neighbour stays in the residual, power a^2 / 2 in the band, so the coherence
    is 1 / (1 + a^2) within 1e-6, for a of 0.5, 1 and 2."""
    n, dt, f = 10_000, 1e-3, 31.6
    t = np.arange(n) * dt
    period = n * dt
    for a in (0.5, 1.0, 2.0):
        response = np.sin(2 * np.pi * f * t) + a * np.sin(2 * np.pi * (f + 1 / period) * t)
        got = _named(_driven(response, dt, np.sin(2 * np.pi * f * t)[None, None], _tones((f, 0))[None])[0])
        assert abs(got["tone1_coherence"] - 1 / (1 + a * a)) <= 1e-6, (a, got["tone1_coherence"])


# ── the flags ───────────────────────────────────────────────────────────────────────────────────────────────────────
def test_a_component_of_no_amplitude_reads_as_absent():
    """A tone whose track holds nothing, or only an offset, reads all its 13 numbers 0; so does a tone of no amplitude
    on the track of another, which reads as it reads alone."""
    n, dt, f, g = 10_000, 1e-3, 31.64, 77.7
    t = np.arange(n) * dt
    rng = np.random.default_rng(5)
    response = np.sin(2 * np.pi * f * t + 0.2) + 0.1 * rng.standard_normal(n)
    drives = np.stack([np.zeros(n), np.full(n, 0.3), np.sin(2 * np.pi * f * t), np.sin(2 * np.pi * f * t)])[:, None]
    tones = np.stack([_tones((f, 0)), _tones((f, 0)), _tones((f, 0), (g, 0)), _tones((f, 0))])
    got = _driven(np.stack([response] * 4), dt, drives, tones)
    assert np.all(got[:2] == 0.0), got[:2]
    assert np.all(got[2, 13:] == 0.0), _named(got[2])
    assert np.abs(got[2] - got[3]).max() <= 1e-6 and _named(got[3])["tone1_present_1f"] == 1.0, (got[2], got[3])


def test_a_component_of_another_kind_reads_as_absent():
    """A drive of a triangular wave, a step or an exponential holds no tone: with no tone listed, all 26 read 0."""
    n, dt = 10_000, 1e-3
    t = np.arange(n) * dt
    rng = np.random.default_rng(7)
    drives = np.stack([_triangle(t, 31.64), np.where(t >= 2.0, 1.0, 0.0), np.where(t >= 1.0, np.exp(-(t - 1.0)), 0.0)])
    response = drives + 0.1 * rng.standard_normal((3, n))
    got = _driven(response, dt, drives[:, None], np.stack([_tones()] * 3))
    assert np.all(got == 0.0), got


def test_a_spontaneous_recording_reads_all_26_as_zero():
    """With no drive and no tones; with a drive of zeros and no tone; and beside a driven recording in one batch: all
    26 read 0, and the driven recording reads what it reads alone."""
    n, dt, f = 10_000, 1e-3, 31.64
    t = np.arange(n) * dt
    rng = np.random.default_rng(9)
    response = rng.standard_normal((2, n))
    response[1] += np.sin(2 * np.pi * f * t)
    assert np.all(_driven(response[:1], dt) == 0.0)
    drives = np.zeros((2, 1, n))
    drives[1, 0] = np.sin(2 * np.pi * f * t)
    tones = np.stack([_tones(), _tones((f, 0))])
    got = _driven(response, dt, drives, tones)
    assert np.all(got[0] == 0.0), got[0]
    assert np.array_equal(got[1], _driven(response[1:], dt, drives[1:], tones[1:])[0])
    assert _named(got[1])["tone1_present_1f"] == 1.0


def test_two_regressors_closer_than_a_bin_leave_the_later_one_out():
    """Two regressors less than a bin, 1/T, apart cannot be told apart by the fit, so the later one in the fit's order
    (every fundamental first, then every second multiple, then every third) is left out, its flag down and its numbers
    0, and every number stays finite: a tone at exactly twice another's frequency leaves the lower one's second multiple
    out; two tones on one track 0.3 bins apart leave the higher one out of its own track's fit, so its drive reads no
    amplitude and all of its numbers read 0; on two tracks, its multiples each within a bin of the lower one's leave it
    out of the response's fit; a multiple within half a bin of the Nyquist limit, its own mirror less than a bin away,
    and a tone with less than a cycle in the recording are left out; a tie at exactly one bin is kept."""
    n, dt, f = 10_000, 1e-3, 31.64
    t = np.arange(n) * dt
    period = n * dt
    rng = np.random.default_rng(11)

    def case(response_freqs, tones, entries=1):
        drive = np.zeros((entries, n))
        for g, e in tones:
            drive[e] += np.sin(2 * np.pi * g * t + 0.3 * e)
        response = sum(np.sin(2 * np.pi * g * t + 1.0) for g in response_freqs) + 0.05 * rng.standard_normal(n)
        return response, drive, _tones(*tones)

    cases = {
        "twice": case((f, 2 * f), ((f, 0), (2 * f, 0))),
        "close on one track": case((f,), ((f, 0), (f + 0.3 / period, 0))),
        "close on two tracks": case((f,), ((f, 0), (f + 0.3 / period, 1)), entries=2),
        "near the limit": case((166.66,), ((166.66, 0),)),
        "less than a cycle": case((0.08,), ((0.08, 0),)),
        "a bin apart": case((f, f + 1 / period), ((f, 0), (f + 1 / period, 0))),
    }
    got = {}
    for name, (response, drive, tones) in cases.items():
        driven = _driven(response, dt, drive[None], tones[None])[0]
        assert np.all(np.isfinite(driven)), name
        got[name] = _named(driven)
    twice = got["twice"]
    assert twice["tone1_present_1f"] == twice["tone2_present_1f"] == 1.0 and twice["tone1_present_2f"] == 0.0, twice
    assert twice["tone1_gain_2f"] == twice["tone1_phase_cos_2f"] == twice["tone1_phase_sin_2f"] == 0.0, twice
    one_track = got["close on one track"]
    assert one_track["tone1_present_1f"] == 1.0 and all(one_track[k] == 0.0 for k in NAMES if k.startswith("tone2_"))
    two_tracks = got["close on two tracks"]
    assert two_tracks["tone1_present_1f"] == 1.0
    assert [two_tracks[f"tone2_present_{k}f"] for k in MULTIPLES] == [0.0, 0.0, 0.0], two_tracks
    near = got["near the limit"]
    assert [near[f"tone1_present_{k}f"] for k in MULTIPLES] == [1.0, 1.0, 0.0], near
    assert all(value == 0.0 for value in got["less than a cycle"].values()), got["less than a cycle"]
    apart = got["a bin apart"]
    assert apart["tone1_present_1f"] == apart["tone2_present_1f"] == 1.0, apart


def test_a_constant_response_reads_every_flag_down_and_every_number_finite():
    """A response that does not move has no amplitude at any multiple and no spread to floor it: as the generic set's
    own flags read 0 for a constant recording, every driven flag reads 0, and every number 0."""
    n, dt, f = 1_000, 1e-3, 31.64
    drive = np.sin(2 * np.pi * f * np.arange(n) * dt)
    got = _driven(np.stack([np.zeros(n), np.full(n, -2.5)]), dt, np.stack([drive[None]] * 2),
                  np.stack([_tones((f, 0), (77.7, 0))] * 2))
    assert np.all(got == 0.0), got


def test_a_recording_with_a_frame_that_is_not_finite_reads_a_row_of_nan():
    """A NaN or an infinity in one frame of the response or of the drive: that row all NaN; its neighbours the numbers
    they read beside a finite recording in its place, bit for bit."""
    n, dt, f = 2_000, 1e-3, 31.64
    t = np.arange(n) * dt
    rng = np.random.default_rng(13)
    drive = np.sin(2 * np.pi * f * t)
    responses = np.stack([np.sin(2 * np.pi * f * t + k) + 0.1 * rng.standard_normal(n) for k in range(3)])
    drives = np.stack([drive[None]] * 3)
    tones = np.stack([_tones((f, 0))] * 3)
    want = _driven(responses, dt, drives, tones)
    for where in ("response", "drive"):
        for bad in (NAN, math.inf, -math.inf):
            r, d = responses.copy(), drives.copy()
            (r[1] if where == "response" else d[1, 0])[n // 3] = bad
            got = _driven(r, dt, d, tones)
            assert np.all(np.isnan(got[1])), (where, bad)
            assert np.array_equal(got[[0, 2]], want[[0, 2]]), (where, bad)


def test_a_drive_that_is_not_finite_reads_nan_whether_or_not_it_holds_a_tone():
    """A drive with a frame that is not finite reads a row of NaN whether it holds no tone (its tones left out, or each
    NaN) or a tone, beside finite drives that read 0 when they hold no tone; version 3's first 47 numbers, read off the
    response alone, stay finite beside the NaN."""
    n, dt, f = 2_000, 1e-3, 31.64
    t = np.arange(n) * dt
    rng = np.random.default_rng(31)
    responses = np.stack([np.sin(2 * np.pi * f * t + k) + 0.1 * rng.standard_normal(n) for k in range(3)])
    for bad in (NAN, math.inf, -math.inf):
        drives = np.stack([np.sin(2 * np.pi * f * t)[None]] * 3)
        drives[1, 0, n // 2] = bad
        for tones in (None, np.stack([_tones()] * 3)):
            got = _driven(responses, dt, drives, tones)
            assert np.all(np.isnan(got[1])) and np.all(got[[0, 2]] == 0.0), (bad, tones)
        got = _driven(responses, dt, drives, np.stack([_tones((f, 0))] * 3))
        assert np.all(np.isnan(got[1])) and np.all(np.isfinite(got[[0, 2]])), bad
        whole = generic_set.version_3(_inputs(responses, dt, drives))
        assert torch.isfinite(whole[:, :47]).all() and torch.isnan(whole[1, 47:]).all(), bad
        assert (whole[[0, 2], 47:] == 0).all(), bad


# ── against the reference ───────────────────────────────────────────────────────────────────────────────────────────
KINDS = ("one", "two on one", "two on two", "beside another kind", "spontaneous")


@pytest.mark.parametrize("device", ["cpu", ON_THE_CARD])
@pytest.mark.parametrize("n", [1000, 10000])
def test_driven_numbers_match_a_float64_reference(n, device):
    """Random recordings of each kind, three of each, at 1 ms, on the processor and on the card (whose FFT is
    cuFFT's): each number within 1e-4 of the reference, every flag equal; the comparison reaches both values of each
    flag of the first tone, and present second tones."""
    dt = 1e-3
    rng = np.random.default_rng(n)
    cases = [_random_case(n, dt, rng, kind) for kind in KINDS for _ in range(3)]
    responses = np.stack([case[0] for case in cases])
    drives = np.stack([case[1] for case in cases])
    tones = np.stack([case[2] for case in cases])
    got = _driven(responses, dt, drives, tones, device)
    for row, (response, drive, tone) in enumerate(cases):
        want = _reference(response, dt, drive, tone)
        for col, name in enumerate(NAMES):
            if name in FLAGS:
                assert got[row, col] == want[name], (row, name, got[row, col], want[name])
            else:
                assert abs(got[row, col] - want[name]) <= 1e-4, (row, name, got[row, col], want[name])
    flags = got[:, [NAMES.index(name) for name in FLAGS]]
    for col in range(3):
        assert set(flags[:, col]) == {0.0, 1.0}, (FLAGS[col], flags[:, col])
    assert flags[:, 3].max() == 1.0, flags[:, 3]


# ── properties ──────────────────────────────────────────────────────────────────────────────────────────────────────
def test_two_tones_are_read_in_order_of_frequency():
    """Two tones given in either order, on one track or on two, read the same 26 numbers, bit for bit, the lower tone
    first; and two at one frequency on two entry points, the drive three times larger on the second, the same in
    either order too, the one on the lower entry point first (the other, less than a bin from it, left out of the
    response's fit), every number its reference's."""
    n, dt = 10_000, 1e-3
    rng = np.random.default_rng(17)
    for kind in ("two on one", "two on two"):
        response, drive, tones = _random_case(n, dt, rng, kind)
        forward = _driven(response, dt, drive[None], tones[None])
        backward = _driven(response, dt, drive[None], tones[None, ::-1].copy())
        assert np.array_equal(forward, backward), kind
        assert _named(forward[0])["tone1_present_1f"] == _named(forward[0])["tone2_present_1f"] == 1.0, kind
        lower = tones[np.argmin(tones[:, 0])]
        want = _reference(response, dt, drive, _tones(tuple(lower), tuple(tones[np.argmax(tones[:, 0])])))
        assert abs(forward[0, NAMES.index("tone1_gain_1f")] - want["tone1_gain_1f"]) <= 1e-4, kind
    f = 31.64
    t = np.arange(n) * dt
    drive = np.stack([np.sin(2 * np.pi * f * t), 3.0 * np.sin(2 * np.pi * f * t + 0.5)])
    response = 0.7 * np.sin(2 * np.pi * f * t + 0.2) + 0.05 * rng.standard_normal(n)
    forward = _driven(response, dt, drive[None], _tones((f, 0), (f, 1))[None])
    backward = _driven(response, dt, drive[None], _tones((f, 1), (f, 0))[None])
    assert np.array_equal(forward, backward), (forward, backward)
    got, want = _named(forward[0]), _reference(response, dt, drive, _tones((f, 1), (f, 0)))
    assert got["tone1_present_1f"] == 1.0 and got["tone2_present_1f"] == 0.0, got
    assert abs(got["tone1_gain_1f"] - math.log(0.7)) <= 0.01, got
    for name in NAMES:
        assert abs(got[name] - want[name]) <= (0.0 if name in FLAGS else 1e-4), (name, got[name], want[name])


@pytest.mark.parametrize("device", ["cpu", ON_THE_CARD])
def test_driven_numbers_are_the_same_alone_and_in_a_batch(device):
    """A batch of 7, float32 (every kind, a constant response and a non-finite one among them), against each row alone
    and each half, bit for bit, at 1,000, 1,001 (an odd length) and 10,000 frames."""
    dt = 1e-3
    for n in (1000, 1001, 10000):
        rng = np.random.default_rng(19 + n)
        cases = [_random_case(n, dt, rng, kind) for kind in KINDS]
        responses = np.stack([case[0] for case in cases] + [np.full(n, 3.0), cases[0][0].copy()])
        responses[-1, n // 2] = NAN
        drives = np.stack([case[1] for case in cases] + [cases[0][1]] * 2)
        tones = np.stack([case[2] for case in cases] + [cases[0][2]] * 2)
        inputs = _inputs(responses, dt, drives, tones, device, torch.float32)
        whole = _bits(generic_set.driven_numbers(inputs))
        for i in range(7):
            alone = _inputs(responses[i:i + 1], dt, drives[i:i + 1], tones[i:i + 1], device, torch.float32)
            assert torch.equal(_bits(generic_set.driven_numbers(alone))[0], whole[i]), (n, i)
        halves = torch.cat([_bits(generic_set.driven_numbers(_inputs(responses[part], dt, drives[part], tones[part],
                                                                      device, torch.float32)))
                            for part in (slice(0, 3), slice(3, 7))])
        assert torch.equal(halves, whole), n


# Each number's tolerance in float32: the largest |float32 - float64| allowed, the recordings read in both. About ten
# times the largest deviation measured on 2 December 2026 over 10 recordings of each kind at 1,000, 10,000 and 60,000
# frames on the processor and as many on the card (gain 1.7e-6, the phase's cosine 1.6e-6 and its sine 1.0e-6, the
# coherence 3.6e-7; every flag the same), rounded up.
FLOAT32_TOLERANCE = {"gain": 2e-5, "phase_cos": 2e-5, "phase_sin": 2e-5, "present": 0.0, "coherence": 4e-6}


def _kind_of(name):
    """A driven number's kind: gain, phase_cos, phase_sin, present or coherence."""
    if name.endswith("coherence"):
        return "coherence"
    return name.split("_", 1)[1].rsplit("_", 1)[0]


@pytest.mark.parametrize("device", ["cpu", ON_THE_CARD])
def test_float32_traces_read_as_float64_ones_within_tolerance(device):
    """Recordings of every kind, response and drive rounded to float32, against the same recordings in float64: every
    flag equal, every number within its tolerance."""
    dt = 1e-3
    for n in (1000, 10000):
        rng = np.random.default_rng(23 + n)
        cases = [_random_case(n, dt, rng, kind) for kind in KINDS for _ in range(4)]
        responses = np.stack([case[0] for case in cases])
        drives = np.stack([case[1] for case in cases])
        tones = np.stack([case[2] for case in cases])
        want = _driven(responses, dt, drives, tones, device, torch.float64)
        got = _driven(responses, dt, drives, tones, device, torch.float32)
        for col, name in enumerate(NAMES):
            bound = FLOAT32_TOLERANCE[_kind_of(name)]
            assert np.all(np.abs(got[:, col] - want[:, col]) <= bound), (device, n, name, got[:, col], want[:, col])


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype feature:UserWarning")
def test_the_driven_numbers_read_nothing_back_to_the_processor_on_the_card():
    """On the card the driven numbers are computed with no read of a value back to the processor (no copy to it, no
    wait on the card), so that they can be captured and replayed: torch's synchronisation check, set to raise, raises
    nothing while a batch of each kind is read, float32 and float64."""
    n, dt = 1000, 1e-3
    rng = np.random.default_rng(29)
    cases = [_random_case(n, dt, rng, kind) for kind in KINDS]
    for dtype in (torch.float32, torch.float64):
        inputs = _inputs(np.stack([c[0] for c in cases]), dt, np.stack([c[1] for c in cases]),
                         np.stack([c[2] for c in cases]), "cuda", dtype)
        generic_set.driven_numbers(inputs)            # the card warmed: its first calls may load libraries
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            out = generic_set.driven_numbers(inputs)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        assert out.shape == (len(cases), 26)
