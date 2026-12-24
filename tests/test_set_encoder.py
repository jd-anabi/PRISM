"""The set encoder (core/SBI/set_encoder.py): the network that reads a row of recordings of different lengths and drives
as one set, each recording an element pooled with its row's; the scaling it holds; and each chosen number's flag.

WHAT THESE LOCK DOWN, on synthetic batches laid out as the set simulation call lays one out (a group a length, the
longest first, each recording's row and slot, its trace, its drive, the generic set's 73 numbers with their flags, its
offset and its log scale, the trace, the offset and the log scale on a variables axis of one, its one variable kept),
for designs of the typed 3D model's development family at 600 and 1,000 frames of 1 ms, on the processor unless marked:
    * The learned part's branches and the clipping are of their widths, kernels, strides and percentiles, and each
      branch reads a recording's trace, or the log of one plus its spectrogram's magnitudes, bit for bit.
    * A batch whose traces, offsets and log scales lie on a variables axis of one reads as the same batch read before
      the axis was there, bit for bit (its scaling, representation, elements, range read and part sums, digests frozen
      here); a group of another count of variables is refused.
    * The representation ignores the order of a row's recordings, within 1e-6; an empty slot changes nothing, bit for
      bit, wherever it lies; and the same batch gives the same bits: each on the processor and on the card.
    * A recording that is not finite is out of its row's pool and out of its count, and nothing of it reaches the
      representation or a gradient; a row with no finite recording is unreadable, its representation finite.
    * A row of one recording and a row of thirty-two both read, each recording reaching its own row alone.
    * The pool is the mean and the maximum of a row's finite elements and the log of their count, and the elements are
      each group's, NaN for a recording that is not finite.
    * The element joins a recording's scaled numbers, its tag summed over its present components (0 for a spontaneous
      recording) and the log of its length placed in the box of lengths.
    * The representation is at least twice the inferred parameters wide, by default the multiple of 8 at or above it.
    * A number whose flag is 0 enters as exactly 0 after scaling, and a flag passes unscaled; the scaling fits a flagged
      number over the recordings where its flag is 1, holds a flag as it is and reads finite recordings alone; each
      number takes the flag its set names, and a number two flags mark is refused.
    * The range the training read starts empty and widens by each finite recording's numbers, offset and log scale,
      raw, a number whose flag is 0 left out; nothing the encoder reads moves it, and it is the encoder's state.
    * The drive's tracks reach the representation, and a group's tracks are made once, never copied again.
    * A batch's lengths are read in runs made from its lengths alone, each run one launch of each layer over its
      recordings padded to its longest: a batch of 513 to 10,000 frames reads as each length read on its own does (a
      reference frozen here), its gradients too, on the processor and on the card; a recording reads alike alone and
      padded beside longer ones, its spectrogram reflected at its own end; a run read again gives the same bits; a
      recording that is not finite reaches none of its run's others; the lengths a run keeps are read from each
      convolution's own geometry, and a branch the padded reading cannot read is refused when the encoder is built.
    * With no part replaced a batch reads as it does with none asked for, bit for bit, and an encoder built with its
      numbers' parts named as one built without them. Each part replaced (the response, the drive and the spectrogram
      the learned part reads, a set's numbers, the offset and the log scale, the tag and the length) changes only its own
      place in the element and only for the recordings that read it, entering a run read padded over each recording's
      own frames and windows alone, a number whose flag is down left 0; nothing replaced moves the range the training
      read; a part the encoder does not read, a value of another shape or one not finite is refused. Each part's sums
      are over the recordings that read it. A set chosen twice is two parts, the second named by its turn, each
      replaced changing only its own numbers.
    * A box of lengths or a group too short for the spectrogram is refused, and so is what the encoder cannot read,
      among it tags of another shape than the batch's and a group whose length is not its frames'.
    * An encoder of one variable is built as before: the same layers, in the same order, and the same first weights
      (their digest frozen here), with no presence flag.
    * An encoder of two variables, x and p, of the development experiment of two variables, the generic set read on
      each and the between set on the pair: each variable's trace is a channel of the trace branch and each one's
      spectrogram bins a block of the spectrogram branch's; what a hidden variable was simulated as, not finite
      included, changes nothing it gives, bit for bit, nor its scaling nor the range read; each variable's offset and
      log scale are scaled by columns of their own, marked by its presence flag; and the parts name each variable,
      one part replacing all of a variable as its pieces replaced do.
    * On the card the encoder reads a batch as the processor does, within the card's rounding, and trains.

Nothing here writes a file or simulates.
"""
import contextlib
import hashlib
import math
import re
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from core import config, rng
from core.experiments import Box, read_experiment
from core.SBI import set_encoder, statistic_sets
from core.SBI.design_draws import DESIGN_FIELDS, Designs, designs_of, draw_designs, length_grid, tag_features
from core.SBI.hybrid import Scaling
from core.SBI.set_encoder import FEWEST_LEARNED_FRAMES, SetEncoder, fit_set_scaling, flags_of
from core.SBI.set_simulation import GROUP_FIELDS, SetBatch, SetGroup

_MODEL = "HairBundleGatingSpring3D"
_CPU = torch.device("cpu")
# The frame interval, in seconds; the lengths a test's designs are drawn at, in frames; and the box they fill, in s.
_FRAME = 0.001
_GRID = (600, 1_000)
_BOX = (0.6, 1.0)
# The generic set whole: its 73 numbers and their flags.
_GENERIC = statistic_sets.choose("generic")
_NAMES = _GENERIC.names
_FLAGS = flags_of(_GENERIC)
_N = len(_NAMES)
_PARAMS = 12
# The development family's drive and tags: one entry point; a tag of its one kind, its entry point, four settings and a
# sign. Its largest amplitude, which a drive is read over.
_ENTRIES, _TAG = 1, 7
_AMPLITUDE = 6e-12
# An absent slot's values in each field of a design.
_ABSENT = {"present": False, "frames": 0, "condition": -1, "kind": -1, "entry": -1, "settings": math.nan,
           "sign": math.nan}


@pytest.fixture(scope="module")
def development():
    """The hair bundle's development experiment."""
    return read_experiment(config.experiments_folder(_MODEL) / "development.json")


@pytest.fixture(scope="module")
def family(development):
    return development.family


# ── the designs and the batches ───────────────────────────────────────────────────────────────────────────────────────
def _drawn(family, rows: int, seed: int) -> Designs:
    """``rows`` designs drawn from ``family`` at the test's lengths."""
    return draw_designs(family, rows, torch.Generator().manual_seed(seed), _GRID)


def _slots_inserted(designs: Designs, at: int, count: int = 1) -> Designs:
    """``designs`` with ``count`` empty slots put before slot ``at`` of every row."""
    def widened(name):
        x = getattr(designs, name)
        empty = torch.full((x.shape[0], count) + tuple(x.shape[2:]), _ABSENT[name], dtype=x.dtype)
        return torch.cat([x[:, :at], empty, x[:, at:]], dim=1)
    return replace(designs, **{name: widened(name) for name in _ABSENT})


def _stacked(*rows: Designs) -> Designs:
    """Designs of one row each stacked into one batch's, each filled with empty slots to the widest, each row's kept
    variables its own."""
    slots = max(int(one.present.shape[1]) for one in rows)
    padded = [_slots_inserted(one, int(one.present.shape[1]), slots - int(one.present.shape[1])) for one in rows]
    return replace(rows[0], **{name: torch.cat([getattr(one, name) for one in padded]) for name in DESIGN_FIELDS})


def _slots_permuted(designs: Designs, row: int, order: list[int]) -> Designs:
    """``designs`` with row ``row``'s first slots in the order ``order``: slot i takes what slot ``order[i]`` held."""
    def permuted(name):
        x = getattr(designs, name).clone()
        x[row, :len(order)] = x[row, order]
        return x
    return replace(designs, **{name: permuted(name) for name in _ABSENT})


def _numbers(generator: torch.Generator) -> torch.Tensor:
    """The generic set's 73 numbers of one recording, made up: each flag 0 or 1, each number it marks 0 where it is 0,
    as the set reads it, and about 2 where it is 1; every other number about 2."""
    values = 2.0 + torch.randn(_N, generator=generator)
    for place, flag in enumerate(_FLAGS):
        if flag == place:
            values[place] = float(torch.rand(1, generator=generator) < 0.5)
    for place, flag in enumerate(_FLAGS):
        if flag >= 0 and flag != place and values[flag] == 0:
            values[place] = 0.0
    return values


def _recorded(designs: Designs, seed: int) -> dict:
    """A made-up recording for each present slot of ``designs``, by its row and slot, as the set simulation call reduces
    one: its trace, standard normal; its drive, its condition's sines at its frames over the family's largest amplitude
    (0 throughout for a spontaneous recording); the generic set's numbers (``_numbers``); its offset and log scale; and
    finite."""
    generator = torch.Generator().manual_seed(seed)
    made = {}
    for row, slot in designs.present.nonzero().tolist():
        frames = int(designs.frames[row, slot])
        t = torch.arange(frames, dtype=torch.float64) * _FRAME
        drive = torch.zeros((_ENTRIES, frames), dtype=torch.float64)
        for kind, entry, settings in zip(designs.kind[row, slot].tolist(), designs.entry[row, slot].tolist(),
                                         designs.settings[row, slot].tolist()):
            if kind >= 0:
                amp, freq, phase, offset = settings
                drive[entry] += (amp * torch.sin(2 * math.pi * freq * t + phase) + offset) / _AMPLITUDE
        made[row, slot] = SimpleNamespace(
            frames=frames, trace=torch.randn(frames, generator=generator), drive=drive.float(),
            numbers=_numbers(generator), offset=float(torch.randn(1, generator=generator)),
            log_scale=float(torch.randn(1, generator=generator)), finite=True)
    return made


def _not_finite(one: SimpleNamespace) -> SimpleNamespace:
    """``one`` as a recording that is not finite: some of its numbers NaN, one infinite, its offset infinite, a few of
    its frames NaN, and marked not finite."""
    numbers, trace = one.numbers.clone(), one.trace.clone()
    numbers[[0, 5, 40]], numbers[10] = math.nan, math.inf
    trace[[3, 300]] = math.nan
    return SimpleNamespace(**{**vars(one), "numbers": numbers, "trace": trace, "offset": math.inf, "finite": False})


def _batch(designs: Designs, recorded: dict, *, device=_CPU) -> SetBatch:
    """The recordings ``recorded`` laid out as the set simulation call lays out a batch: a group for each length, the
    longest first, each group's recordings by row and slot, each one's trace, offset and log scale on a variables axis
    of one, its row's kept variables beside them, every tensor on ``device``."""
    groups = []
    for frames in sorted({one.frames for one in recorded.values()}, reverse=True):
        places = sorted(place for place, one in recorded.items() if one.frames == frames)
        ones = [recorded[place] for place in places]
        rows = torch.tensor([row for row, _slot in places], dtype=torch.int64)
        groups.append(SetGroup(
            frames=frames, row=rows.to(device),
            slot=torch.tensor([slot for _row, slot in places], dtype=torch.int64, device=device),
            traces=torch.stack([one.trace for one in ones])[:, None, :].to(device),
            drive=torch.stack([one.drive for one in ones]).to(device),
            statistics=torch.stack([one.numbers for one in ones]).to(device),
            offset=torch.tensor([[one.offset] for one in ones], dtype=torch.float32, device=device),
            log_scale=torch.tensor([[one.log_scale] for one in ones], dtype=torch.float32, device=device),
            kept=designs.kept[rows].to(device),
            finite=torch.tensor([one.finite for one in ones], dtype=torch.bool, device=device)))
    return SetBatch(groups=tuple(groups), designs=designs, rows=int(designs.present.shape[0]))


def _group(frames: int, numbers: torch.Tensor, offset: torch.Tensor, log_scale: torch.Tensor,
           finite: torch.Tensor) -> SetGroup:
    """A group of recordings that holds what the scaling reads, their traces and drive 0, each its own row, its one
    variable kept."""
    n = numbers.shape[0]
    return SetGroup(frames=frames, row=torch.arange(n), slot=torch.zeros(n, dtype=torch.int64),
                    traces=torch.zeros((n, 1, frames)), drive=torch.zeros((n, 1, frames)), statistics=numbers.float(),
                    offset=offset.float()[:, None], log_scale=log_scale.float()[:, None],
                    kept=torch.ones((n, 1), dtype=torch.bool), finite=finite)


# ── the encoder ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _wide(n: int) -> Scaling:
    """A scaling of ``n`` numbers whose bounds no input here reaches, standardising by nothing."""
    columns = n + 2
    return Scaling(lo=torch.full((columns,), -50.0), hi=torch.full((columns,), 50.0), mean=torch.zeros(columns),
                   std=torch.ones(columns))


def _encoder(scaling: Scaling | None = None, *, seed: int = 0, device=_CPU, **given) -> SetEncoder:
    """An encoder of the generic set's numbers and flags for the development family's recordings in the test's box and
    twelve parameters, ``given`` changing any of it, its weights drawn under ``seed`` on the processor and moved to
    ``device``; its scaling ``_wide``'s unless one is given."""
    arguments = dict(n_numbers=_N, scaling=_wide(_N) if scaling is None else scaling, flags=_FLAGS,
                     n_entries=_ENTRIES, n_tag=_TAG, n_params=_PARAMS, length_box=_BOX, frame_interval=_FRAME)
    arguments.update(given)
    with rng.seeded(seed, _CPU):
        return SetEncoder(**arguments).to(device)


def _inputs_to(module: torch.nn.Module) -> tuple[list, object]:
    """What ``module`` is handed, call by call, while the hook returned is held."""
    seen = []
    return seen, module.register_forward_hook(lambda _module, args, _out: seen.append(args[0].detach().clone()))


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    """A float32 tensor's bits, so that equal means bit for bit."""
    return tensor.detach().contiguous().view(torch.int32)


def _shapes(network, kind) -> list[tuple]:
    if kind is torch.nn.Conv1d:
        return [(m.in_channels, m.out_channels, m.kernel_size[0], m.stride[0], m.padding[0])
                for m in network if isinstance(m, kind)]
    return [(m.in_features, m.out_features) for m in network if isinstance(m, kind)]


# ── the network ───────────────────────────────────────────────────────────────────────────────────────────────────────
def test_the_branches_and_the_clipping_are_of_their_shapes(development, family):
    """The learned part's two branches and the scaling's percentiles: convolutions of widths 16, 32, 64, 64, 64 and 64,
    kernel 9, stride 4 and padding 4 over the trace, and of widths 128, 64 and 64, kernel 3, over its spectrogram
    (windows of 1,024 frames, 256 apart, under a Hann window, the log of one plus each magnitude), each input clipped at
    its 0.1 and 99.9 percentiles; each branch reads a spontaneous recording's trace, and the log of one plus its
    spectrogram's magnitudes, bit for bit. The trace branch reads the response and each drive track, a channel each;
    the tag, element and final networks are of their widths, a GELU between their two layers; and the shortest
    recording the learned part reads is 513 frames."""
    assert set_encoder._TRACE_WIDTHS == (16, 32, 64, 64, 64, 64)
    assert (set_encoder._TRACE_KERNEL, set_encoder._TRACE_STRIDE) == (9, 4)
    assert (set_encoder._N_FFT, set_encoder._HOP) == (1024, 256)
    assert set_encoder._SPECTROGRAM_WIDTHS == (128, 64, 64)
    assert set_encoder._SPECTROGRAM_KERNEL == 3
    assert set_encoder._CLIPPED_AT == (0.1, 99.9)
    assert FEWEST_LEARNED_FRAMES == 513

    encoder = _encoder()
    widths = (16, 32, 64, 64, 64, 64)
    assert _shapes(encoder.trace_branch, torch.nn.Conv1d) == [
        (one, other, 9, 4, 4) for one, other in zip((1 + _ENTRIES,) + widths[:-1], widths)]
    assert _shapes(encoder.spectrogram_branch, torch.nn.Conv1d) == [(513, 128, 3, 1, 1), (128, 64, 3, 1, 1),
                                                                     (64, 64, 3, 1, 1)]
    assert _shapes(encoder.tag_network, torch.nn.Linear) == [(_TAG, 32), (32, 32)]
    assert _shapes(encoder.element_network, torch.nn.Linear) == [(4 * 64 + _N + 2 + 32 + 1, 128), (128, 64)]
    assert _shapes(encoder.final_network, torch.nn.Linear) == [(2 * 64 + 1, 128), (128, 24)]
    for network in (encoder.tag_network, encoder.element_network, encoder.final_network):
        assert isinstance(network[1], torch.nn.GELU)
    assert torch.equal(encoder.window, torch.hann_window(1024))

    # An encoder of no numbers and no drive reading three spontaneous recordings of 1,000 frames: its trace branch reads
    # each trace as one channel, its spectrogram branch the log of one plus the magnitudes of the trace's transform.
    frames = 1_000
    trace = torch.randn((3, frames), generator=torch.Generator().manual_seed(1))
    mine = _encoder(_wide(0), n_numbers=0, flags=(), n_entries=0)
    alone = designs_of(development, [(None, frames)])
    designs = _stacked(alone, alone, alone)
    batch = SetBatch(groups=(SetGroup(frames=frames, row=torch.arange(3), slot=torch.zeros(3, dtype=torch.int64),
                                      traces=trace[:, None, :], drive=torch.zeros((3, 0, frames)),
                                      statistics=torch.zeros((3, 0)), offset=torch.zeros((3, 1)),
                                      log_scale=torch.zeros((3, 1)), kept=torch.ones((3, 1), dtype=torch.bool),
                                      finite=torch.ones(3, dtype=torch.bool)),), designs=designs, rows=3)
    hooks = [_inputs_to(branch) for branch in (mine.trace_branch, mine.spectrogram_branch)]
    mine(batch, tag_features(designs, family))
    spectrum = torch.stft(trace, 1024, 256, window=torch.hann_window(1024), return_complex=True)
    for (seen, hook), expected in zip(hooks, (trace[:, None, :], torch.log1p(spectrum.abs()))):
        hook.remove()
        assert torch.equal(seen[0], expected)


#: What the encoder below read of its batch, each sha256 over its dtype's name, its element count and its bytes, never
#: its shape, read before a recording's trace, offset and log scale were laid on a variables axis.
_AXIS_DIGESTS = {
    "scaling": "4258aa0c6d68927cef19a8f1d0ed8d6b49e8d2f244cf2585113b61d34a1df7a2",
    "representation": "c1cc7731789b2c30d2eccf95fa7e0b7f509f8542c9b57638681a1ed473c7a826",
    "readable": "2d1d578aa7e4739e6ecc5e67bf05effecd1a03b1c34244632005128469e82ba5",
    "elements": "49e8f1b1cff9f110350b05b1cc4e40e67cdd97ff95d6584c7b5d6733402f7fdb",
    "seen": "2311cf65509eb811e0577d2b2a5df80d1a83102ae9e1562f45afc8211a352cda",
    "part sums": "d372ea31d8574d91f3e5157733c08b0c5b02d0fdf7ee6b2b76e4ea346da4d734",
    "part counts": "69af679bdde83356c5176f88282fc504f669b15f89689e0e09f01f8e6745ee0f",
}


def _digest(tensor: torch.Tensor) -> str:
    """A tensor's sha256 over its dtype's name, its element count and its bytes, never its shape: equal means the same
    numbers in the same order, bit for bit, however they are laid out."""
    flat = tensor.detach().to("cpu").contiguous()
    data = flat.to(torch.uint8) if flat.dtype == torch.bool else flat
    digest = hashlib.sha256(f"{flat.dtype}|{flat.numel()}|".encode("utf-8"))
    digest.update(data.numpy().tobytes())
    return digest.hexdigest()


def test_the_encoder_reads_a_variables_axis_of_one_as_it_read_a_trace(family):
    """A batch of one variable, each recording's trace (variables, frames) and its offset and log scale one a variable,
    reads as the same batch read before the axis was there, bit for bit, on the processor: the scaling fitted on it,
    the representation of an encoder of that scaling at a seed and whether each row reads, the elements, the range the
    training read once widened by it, and each part's sums and counts. The batch's lengths, 600, 700 and 1,000 frames,
    are read both padded (600 and 700, one run) and alone (1,000), and one recording of 700 frames is not finite."""
    designs = draw_designs(family, 6, torch.Generator().manual_seed(21), (600, 700, 1_000))
    recorded = _recorded(designs, seed=22)
    spoiled = sorted(place for place, one in recorded.items() if one.frames == 700)[0]
    recorded[spoiled] = _not_finite(recorded[spoiled])
    batch, tags = _batch(designs, recorded), tag_features(designs, family)
    assert [group.frames for group in batch.groups] == [1_000, 700, 600]
    for group in batch.groups:
        n = int(group.row.shape[0])
        assert tuple(group.traces.shape) == (n, 1, group.frames)
        assert tuple(group.offset.shape) == tuple(group.log_scale.shape) == tuple(group.kept.shape) == (n, 1)
        assert bool(group.kept.all())
    assert set_encoder.read_buckets([group.frames for group in batch.groups]) == ((600, 700), (1_000,))
    scaling = fit_set_scaling(batch, _FLAGS)
    encoder = _encoder(scaling, seed=23)
    representation, readable = encoder(batch, tags)
    elements = torch.cat(encoder.elements(batch, tags))
    encoder.widen(batch)
    sums = encoder.part_sums(batch, tags)
    read = {"scaling": torch.cat([scaling.lo, scaling.hi, scaling.mean, scaling.std]),
            "representation": representation, "readable": readable, "elements": elements,
            "seen": torch.cat([encoder.seen_lo, encoder.seen_hi]),
            "part sums": torch.cat([total.reshape(-1) for total, _count in sums.values()]),
            "part counts": torch.cat([count.reshape(-1) for _total, count in sums.values()])}
    assert list(sums) == ["response", "drive", "spectrogram", "offset_scale", "tag", "log_length"]
    assert {name: _digest(value) for name, value in read.items()} == _AXIS_DIGESTS


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_the_representation_ignores_the_order_of_a_rows_recordings(family, device):
    """A row's recordings put in another order among its slots, each with its condition and its length, give the row's
    representation within 1e-6, and every other row's too, on the processor and on the card: the order is read by the
    pool's sum alone, and that by its rounding."""
    designs = _drawn(family, 6, seed=2)
    recorded = _recorded(designs, seed=3)
    encoder = _encoder(device=torch.device(device))
    want, readable = encoder(_batch(designs, recorded, device=device), tag_features(designs, family))
    counts = designs.present.sum(dim=1)
    row = int(torch.argmax(counts))
    count = int(counts[row])
    assert count >= 3, count
    order = list(range(count))[1::2] + list(range(count))[0::2]
    permuted = _slots_permuted(designs, row, order)
    moved = {place: one for place, one in recorded.items() if place[0] != row}
    moved.update({(row, slot): recorded[row, was] for slot, was in enumerate(order)})
    got, readable_got = encoder(_batch(permuted, moved, device=device), tag_features(permuted, family))
    assert torch.equal(readable_got, readable) and bool(readable.all())
    torch.testing.assert_close(got, want, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_an_empty_slot_changes_nothing(family, device):
    """An empty slot changes nothing, bit for bit, on the processor and on the card: the same recordings with an empty
    slot put first, after each row's first slot and after its last, every recording after it moved one slot on, give
    the same representations, the same readable rows and the same elements."""
    designs = _drawn(family, 5, seed=4)
    recorded = _recorded(designs, seed=5)
    encoder = _encoder(device=torch.device(device))
    batch, tags = _batch(designs, recorded, device=device), tag_features(designs, family)
    want, readable = encoder(batch, tags)
    elements = encoder.elements(batch, tags)
    for at in (0, 1, int(designs.present.shape[1])):
        wider = _slots_inserted(designs, at)
        moved = {(row, slot + int(slot >= at)): one for (row, slot), one in recorded.items()}
        wider_batch, wider_tags = _batch(wider, moved, device=device), tag_features(wider, family)
        assert wider_tags.shape[1] == tags.shape[1] + 1
        got, readable_got = encoder(wider_batch, wider_tags)
        assert torch.equal(_bits(got), _bits(want)) and torch.equal(readable_got, readable), at
        assert all(torch.equal(_bits(one), _bits(other))
                   for one, other in zip(encoder.elements(wider_batch, wider_tags), elements)), at


def test_a_recording_that_is_not_finite_is_out_of_the_pool_and_its_count(family):
    """A recording that is not finite (numbers NaN and infinite, its offset infinite and frames NaN, marked so) is out
    of its row's pool and out of its count: every row's representation is the one it has without the recording, within
    1e-6, and the row's count is one less; nothing of the recording reaches the representation or a weight's gradient,
    both finite."""
    designs = _drawn(family, 4, seed=6)
    recorded = _recorded(designs, seed=7)
    counts = designs.present.sum(dim=1)
    row = int(torch.argmax(counts))
    count = int(counts[row])
    assert count >= 2, count
    spoiled = dict(recorded)
    spoiled[row, 1] = _not_finite(recorded[row, 1])
    without = {place: one for place, one in recorded.items() if place != (row, 1)}
    encoder = _encoder()
    tags = tag_features(designs, family)
    seen, hook = _inputs_to(encoder.final_network[0])
    got, readable = encoder(_batch(designs, spoiled), tags)
    want, readable_want = encoder(_batch(designs, without), tags)
    hook.remove()
    assert bool(torch.isfinite(got).all()) and torch.equal(readable, readable_want) and bool(readable.all())
    torch.testing.assert_close(got, want, rtol=0.0, atol=1e-6)
    pooled, pooled_without = seen
    assert torch.equal(pooled[:, -1], pooled_without[:, -1])
    assert float(pooled[row, -1]) == pytest.approx(math.log(count - 1), abs=1e-6)

    encoder.zero_grad()
    representation, _ = encoder(_batch(designs, spoiled), tags)
    representation.sum().backward()
    assert all(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
               for parameter in encoder.parameters())


def test_a_row_with_no_finite_recording_is_unreadable(family):
    """A row whose every recording is not finite, and a row with no recording at all, are unreadable, and their
    representations are finite, the final network's reading of a pool of zeros; the readable row reads as it does
    alone, within 1e-6."""
    designs = _drawn(family, 3, seed=8)
    recorded = _recorded(designs, seed=9)
    spoiled = {place: _not_finite(one) if place[0] == 1 else one for place, one in recorded.items() if place[0] != 2}
    assert any(place[0] == 1 for place in spoiled)
    encoder = _encoder()
    tags = tag_features(designs, family)
    got, readable = encoder(_batch(designs, spoiled), tags)
    assert readable.tolist() == [True, False, False]
    assert bool(torch.isfinite(got).all())
    nothing = encoder.final_network(torch.zeros((1, 2 * encoder.element_width + 1)))
    for unreadable in (1, 2):
        torch.testing.assert_close(got[unreadable], nothing[0], rtol=0.0, atol=1e-6)

    first = replace(designs, **{name: getattr(designs, name)[:1] for name in DESIGN_FIELDS})
    alone, readable_alone = encoder(_batch(first, {place: one for place, one in recorded.items() if place[0] == 0}),
                                    tags[:1])
    assert readable_alone.tolist() == [True]
    torch.testing.assert_close(got[0], alone[0], rtol=0.0, atol=1e-6)


def test_one_recording_and_thirty_two_both_read(development, family):
    """A row of one spontaneous recording and a row of thirty-two (eight spontaneous, twenty-four under the development
    experiment's tone, at both lengths) both read: each readable and finite, its count's log 0 and log 32; and a change
    to the one recording, or to the first or the last of the thirty-two, moves its own row's representation and leaves
    the other's within 1e-6."""
    one = designs_of(development, [(None, 600)])
    many = designs_of(development, [(None, 600)] * 4 + [(None, 1_000)] * 4 + [("tone", 600)] * 12
                      + [("tone", 1_000)] * 12)
    designs = _stacked(one, many)
    assert designs.present.sum(dim=1).tolist() == [1, 32]
    recorded = _recorded(designs, seed=10)
    encoder = _encoder()
    tags = tag_features(designs, family)
    seen, hook = _inputs_to(encoder.final_network[0])
    got, readable = encoder(_batch(designs, recorded), tags)
    hook.remove()
    assert got.shape == (2, encoder.width) and readable.tolist() == [True, True] and bool(torch.isfinite(got).all())
    assert seen[0][:, -1].tolist() == pytest.approx([0.0, math.log(32)], abs=1e-6)
    for place in ((0, 0), (1, 0), (1, 31)):
        changed = dict(recorded)
        changed[place] = SimpleNamespace(**{**vars(recorded[place]),
                                            "trace": torch.sin(torch.arange(recorded[place].frames) * 0.3)})
        moved, _ = encoder(_batch(designs, changed), tags)
        row = place[0]
        assert float((moved[row] - got[row]).detach().abs().max()) > 1e-5, place
        torch.testing.assert_close(moved[1 - row], got[1 - row], rtol=0.0, atol=1e-6)


def test_the_pool_is_the_mean_the_maximum_and_the_log_count_of_the_elements(family):
    """A row's pool is the mean and the maximum of its finite recordings' elements and the log of their count, and 0
    throughout for a row with none; the elements are each group's, a recording a row in the group's order, finite for a
    finite recording and NaN throughout for one that is not."""
    designs = _drawn(family, 4, seed=24)
    recorded = _recorded(designs, seed=25)
    recorded[0, 0] = _not_finite(recorded[0, 0])
    for place in [place for place in recorded if place[0] == 3]:
        recorded[place] = _not_finite(recorded[place])
    encoder = _encoder()
    batch, tags = _batch(designs, recorded), tag_features(designs, family)
    elements = encoder.elements(batch, tags)
    assert [tuple(one.shape) for one in elements] == [(int(group.row.numel()), 64) for group in batch.groups]
    for group, one in zip(batch.groups, elements):
        assert bool(torch.isnan(one[~group.finite]).all()) and bool(torch.isfinite(one[group.finite]).all())
    seen, hook = _inputs_to(encoder.final_network[0])
    encoder(batch, tags)
    hook.remove()
    rows = torch.cat([group.row for group in batch.groups])
    finite = torch.cat([group.finite for group in batch.groups])
    vectors = torch.cat(elements).double()
    for row in range(4):
        mine = vectors[(rows == row) & finite]
        want = (torch.cat([mine.mean(dim=0), mine.amax(dim=0), torch.tensor([math.log(mine.shape[0])])])
                if mine.shape[0] else torch.zeros(2 * 64 + 1, dtype=torch.float64))
        torch.testing.assert_close(seen[0][row].double(), want, rtol=0.0, atol=1e-6)
    assert not bool(seen[0][3].any())


def test_the_element_joins_the_numbers_the_tag_and_the_length(family):
    """Without the learned part the element network reads each recording's scaled numbers, offset and log scale; then
    its tag, the tag network's reading of each present component summed over its components, 0 throughout for a
    spontaneous recording; then the log of its length placed in the box of lengths, -0.5 at the box's shortest, 0.5 at
    its longest and between as the logs lie, and 0 in a box of one length."""
    designs = _drawn(family, 6, seed=29)
    batch, tags = _batch(designs, _recorded(designs, seed=30)), tag_features(designs, family)
    rows = torch.cat([group.row for group in batch.groups])
    slots = torch.cat([group.slot for group in batch.groups])
    frames = [group.frames for group in batch.groups for _ in range(int(group.row.numel()))]
    components, present = tags[rows, slots], designs.kind[rows, slots] >= 0
    counts = present.sum(dim=1)
    assert {0, 1, 2} <= set(counts.tolist())
    between = {n: (math.log(n * _FRAME) - math.log(0.5)) / (math.log(2.0) - math.log(0.5)) - 0.5 for n in _GRID}
    for box, length in (((0.6, 1.0), {600: -0.5, 1_000: 0.5}), ((0.5, 2.0), between)):
        encoder = _encoder(learned=False, length_box=box)
        seen, hook = _inputs_to(encoder.element_network[0])
        encoder(batch, tags)
        hook.remove()
        joined = torch.cat(seen)
        assert joined.shape == (len(frames), _N + 2 + 32 + 1)
        with torch.no_grad():
            want = (encoder.tag_network(components) * present[..., None]).sum(dim=1)
        torch.testing.assert_close(joined[:, _N + 2:-1], want, rtol=0.0, atol=1e-6)
        assert not bool(joined[counts == 0, _N + 2:-1].any())
        assert joined[:, -1].tolist() == pytest.approx([length[n] for n in frames], abs=1e-6)

    one_length = draw_designs(family, 2, torch.Generator().manual_seed(31), (800,))
    encoder = _encoder(learned=False, length_box=(0.8, 0.8))
    seen, hook = _inputs_to(encoder.element_network[0])
    encoder(_batch(one_length, _recorded(one_length, seed=32)), tag_features(one_length, family))
    hook.remove()
    assert not bool(torch.cat(seen)[:, -1].any())


def test_a_groups_tracks_are_made_once(family):
    """Reading a group makes its tracks, its trace and its drive joined, once: every tensor of the tracks' shape made
    while the elements are read shares one storage, so that no second copy of a group's frames is held."""
    designs = _drawn(family, 3, seed=39)
    batch, tags = _batch(designs, _recorded(designs, seed=42)), tag_features(designs, family)
    shapes = {(int(group.row.numel()), 1 + _ENTRIES, group.frames) for group in batch.groups}
    made = {}

    class Made(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for one in out if isinstance(out, (tuple, list)) else (out,):
                if isinstance(one, torch.Tensor) and tuple(one.shape) in shapes:
                    made.setdefault(tuple(one.shape), set()).add(one.untyped_storage().data_ptr())
            return out

    encoder = _encoder()
    with Made():
        encoder.elements(batch, tags)
    assert set(made) == shapes and all(len(storages) == 1 for storages in made.values()), made


def test_the_representation_is_at_least_twice_the_parameters_wide(family):
    """By default the representation is the multiple of 8 at or above twice the inferred parameters: 8 for one to four
    parameters, 16 for five, 24 for twelve, 32 for thirteen and 80 for forty; a width given is taken from twice the
    parameters up, and one below is refused."""
    designs = _drawn(family, 2, seed=11)
    batch, tags = _batch(designs, _recorded(designs, seed=12)), tag_features(designs, family)
    for n_params, want in ((1, 8), (3, 8), (4, 8), (5, 16), (12, 24), (13, 32), (40, 80)):
        encoder = _encoder(n_params=n_params, learned=False)
        got, _ = encoder(batch, tags)
        assert encoder.width == want >= 2 * n_params and got.shape == (2, want), n_params
    assert _encoder(n_params=12, width=24).width == 24
    assert _encoder(n_params=12, width=30, learned=False)(batch, tags)[0].shape == (2, 30)
    with pytest.raises(ValueError, match="at least twice the inferred parameters wide, 24 for 12; got a width of 23"):
        _encoder(n_params=12, width=23)


# ── the scaling and the flags ─────────────────────────────────────────────────────────────────────────────────────────
def test_a_number_whose_flag_is_down_stays_zero_after_scaling(family):
    """A number whose flag is 0 enters the element as exactly 0, though the scaling, its mean fitted where its flag is
    1, would standardise its 0 to something else; where its flag is 1 it is clipped and standardised as every number
    without a flag is; and a flag enters as it is, 0 or 1, whatever the scaling holds for it."""
    designs = _drawn(family, 8, seed=13)
    recorded = _recorded(designs, seed=14)
    batch, tags = _batch(designs, recorded), tag_features(designs, family)
    scaling = fit_set_scaling(batch, _FLAGS)
    flags, own = torch.tensor(_FLAGS), torch.arange(_N)
    is_flag = flags == own
    skewed = Scaling(*(torch.where(torch.cat([is_flag, torch.zeros(2, dtype=torch.bool)]), torch.full_like(part, value),
                                   part) for part, value in zip((scaling.lo, scaling.hi, scaling.mean, scaling.std),
                                                                (-1.0, 3.0, 0.25, 4.0))))
    inputs = torch.cat([group.statistics for group in batch.groups])
    flag_value = inputs[:, torch.where(flags >= 0, flags, own)]
    marked = (flags >= 0) & ~is_flag
    down, up = marked & (flag_value == 0), marked & (flag_value == 1)
    plain = (flags < 0).expand_as(inputs)
    assert bool(down.any()) and bool(up.any()) and set(inputs[:, is_flag].unique().tolist()) == {0.0, 1.0}
    for held in (scaling, skewed):
        encoder = _encoder(held, learned=False)
        seen, hook = _inputs_to(encoder.element_network[0])
        encoder(batch, tags)
        hook.remove()
        scaled = torch.cat(seen)[:, :_N]
        standardised = (torch.minimum(torch.maximum(inputs, held.lo[:_N]), held.hi[:_N]) - held.mean[:_N]) / held.std[:_N]
        assert bool((scaled[down] == 0).all())
        assert bool((standardised[down] != 0).any())
        assert torch.equal(scaled[:, is_flag], inputs[:, is_flag])
        torch.testing.assert_close(scaled[up | plain], standardised[up | plain])


def test_the_set_scaling_reads_a_flagged_number_where_its_flag_is_up():
    """The scaling is fitted over the finite recordings alone, of every group: each number, the offset and the log
    scale clipped at its 0.1 and 99.9 percentiles, as numpy computes them, and standardised by the clipped values' mean
    and standard deviation (one of 0 read as 1); a flagged number over the recordings where its flag is 1 alone, and
    held at 0 when its flag is 1 for none; a flag held as it is, clipped at 0 and 1, less 0, over 1. With no finite
    recording it is refused."""
    # a number with long tails; a flag and the number it marks; a flag that is never 1 and its number; a constant
    flags = (-1, 1, 1, 3, 3, -1)
    n = 600
    generator = torch.Generator().manual_seed(15)
    numbers = torch.zeros((n, 6))
    numbers[:, 0] = torch.tan(math.pi * (torch.rand(n, generator=generator) - 0.5))
    numbers[:, 1] = (torch.rand(n, generator=generator) < 0.3).float()
    numbers[:, 2] = torch.where(numbers[:, 1] == 1, 5.0 + torch.randn(n, generator=generator), 0.0)
    numbers[:, 5] = 2.5
    offset, log_scale = 3.0 * torch.randn(n, generator=generator), torch.randn(n, generator=generator)
    finite = torch.ones(n, dtype=torch.bool)
    bad = [3, 50, 51, 599]
    finite[bad] = False
    numbers[3, 0], numbers[50, 1], numbers[50, 2], offset[51], numbers[599, 0] = math.nan, 1.0, 1e30, math.inf, -1e30
    batch = SetBatch(groups=(_group(8, numbers[:400], offset[:400], log_scale[:400], finite[:400]),
                             _group(4, numbers[400:], offset[400:], log_scale[400:], finite[400:])),
                     designs=None, rows=n)
    scaling = fit_set_scaling(batch, flags)

    columns = torch.cat([numbers, offset[:, None], log_scale[:, None]], dim=1).double().numpy()[finite.numpy()]

    def fitted(values):
        lo, hi = np.percentile(values, (0.1, 99.9))
        clipped = np.clip(values, lo, hi)
        return lo, hi, clipped.mean(), clipped.std() if clipped.std() > 0 else 1.0

    want = [fitted(columns[:, 0]), (0.0, 1.0, 0.0, 1.0), fitted(columns[columns[:, 1] == 1, 2]), (0.0, 1.0, 0.0, 1.0),
            (0.0, 0.0, 0.0, 1.0), (2.5, 2.5, 2.5, 1.0), fitted(columns[:, 6]), fitted(columns[:, 7])]
    for got, expected in zip((scaling.lo, scaling.hi, scaling.mean, scaling.std), zip(*want)):
        assert got.shape == (8,) and got.dtype == torch.float32
        np.testing.assert_allclose(got.numpy(), np.array(expected), rtol=1e-6, atol=1e-7)
    assert float(scaling.lo[0]) > float(numbers[finite, 0].min()) and float(scaling.mean[2]) > 4.0

    none_left = SetBatch(groups=tuple(replace(group, finite=torch.zeros_like(group.finite))
                                      for group in batch.groups), designs=None, rows=n)
    with pytest.raises(ValueError, match="none of the 600 handed in is"):
        fit_set_scaling(none_left, flags)


def test_each_number_takes_the_flag_its_set_names():
    """Each chosen number's flag is the place of the flag its set says marks it, a flag's its own place, and -1 for a
    number no flag marks: in the generic set whole (the peak's clarity marking the four numbers around the peak and the
    bicoherence at it, the crossings' count marking their spread, each multiple of each tone marking its gain and its
    phase and, at the fundamental, the coherence), in part (a flag chosen without what it marks among it), and in two
    sets chosen together, the second's places after the first's."""
    at = _NAMES.index
    assert len(_FLAGS) == _N == 73
    for name in ("envelope_cv", "inst_freq_spread", "phase_diffusion", "envelope_freq_corr", "bicoherence_peak"):
        assert _FLAGS[at(name)] == at("peak_clear"), name
    assert _FLAGS[at("crossing_cv")] == at("crossings_enough")
    marked = {"envelope_cv", "inst_freq_spread", "phase_diffusion", "envelope_freq_corr", "bicoherence_peak",
              "crossing_cv"}
    flags = {"peak_clear", "crossings_enough"}
    for tone in (1, 2):
        for k in (1, 2, 3):
            flag = f"tone{tone}_present_{k}f"
            flags.add(flag)
            for name in (f"tone{tone}_gain_{k}f", f"tone{tone}_phase_cos_{k}f", f"tone{tone}_phase_sin_{k}f"):
                assert _FLAGS[at(name)] == at(flag), name
                marked.add(name)
        assert _FLAGS[at(f"tone{tone}_coherence")] == at(f"tone{tone}_present_1f")
        marked.add(f"tone{tone}_coherence")
    for place, name in enumerate(_NAMES):
        if name in flags:
            assert _FLAGS[place] == place, name
        elif name not in marked:
            assert _FLAGS[place] == -1, name
    assert (len(flags), len(marked)) == (8, 26)

    part = statistic_sets.choose("generic", ["band_01", "crossing_cv"])
    assert part.names == ("band_01", "crossing_cv", "crossings_enough") and flags_of(part) == (-1, 2, 2)
    peak = statistic_sets.choose("generic", ["peak"])
    assert peak.names == ("peak_freq", "peak_width", "peak_clear") and flags_of(peak) == (-1, -1, 2)
    features = statistic_sets.choose("features", ["B"])
    joined = flags_of([part, features])
    assert len(joined) == 3 + len(features.names) and joined[:3] == (-1, 2, 2)
    flagged_there = 0
    for place, name in enumerate(features.names):
        marking = [flag for flag, numbers in features.set.flags.items() if name in numbers]
        if name in features.set.flags:
            assert joined[3 + place] == 3 + place, name
        elif marking:
            assert joined[3 + place] == 3 + features.names.index(marking[0]), name
            flagged_there += 1
        else:
            assert joined[3 + place] == -1, name
    assert flagged_there >= 1


def test_a_number_two_flags_mark_is_refused():
    """The encoder reads one flag a number: the flags of a set two of whose flags mark the same number are refused,
    alone or chosen beside another set, naming the number and both flags; a set whose flags mark each number once is
    read."""
    def made(flags):
        return statistic_sets.Chosen(statistic_sets.StatisticSet(
            name="made", version=1, names=("level", "clear", "steady"), flags=flags, groups={},
            compute=lambda inputs: None), (0, 1, 2))

    assert flags_of(made({"clear": ("level",)})) == (1, 1, -1)
    twice = made({"clear": ("level",), "steady": ("level",)})
    for chosen in (twice, [made({"clear": ("level",)}), twice]):
        with pytest.raises(ValueError, match="'level'.*two flags, 'clear' and 'steady'"):
            flags_of(chosen)


# ── the range the training read ───────────────────────────────────────────────────────────────────────────────────────
def _range_of(*batches: SetBatch) -> tuple[torch.Tensor, torch.Tensor]:
    """Each input's least and largest over ``batches``' finite recordings, raw: its numbers, offset and log scale, a
    number whose flag is 0 left out and a flag read always; +inf and -inf where none is read."""
    place, own = torch.tensor(_FLAGS + (-1, -1)), torch.arange(_N + 2)
    marked, at = (place >= 0) & (place != own), torch.where(place >= 0, place, own)
    inputs = torch.cat([torch.cat([group.statistics, group.offset, group.log_scale], dim=1)
                        for batch in batches for group in batch.groups]).cpu()
    finite = torch.cat([group.finite for batch in batches for group in batch.groups]).cpu()
    read = finite[:, None] & ~(marked & (inputs[:, at] == 0))
    return torch.where(read, inputs, math.inf).amin(dim=0), torch.where(read, inputs, -math.inf).amax(dim=0)


def _loud_and_not_finite(one: SimpleNamespace) -> SimpleNamespace:
    """``one`` as a recording that is not finite, every number, its offset and its log scale 1e9."""
    return SimpleNamespace(**{**vars(one), "numbers": torch.full_like(one.numbers, 1e9), "offset": 1e9,
                              "log_scale": 1e9, "finite": False})


def test_the_range_the_training_read_starts_empty_and_widens_by_each_recordings_inputs(family):
    """The range the training read (``seen_lo``, ``seen_hi``) starts empty, +inf and -inf, and ``widen`` takes each
    input's least and largest over a batch's finite recordings, raw, as the scaling's clip reads them: each number, the
    offset and the log scale, a number whose flag is 0 left out and a flag read always, a recording that is not finite
    left out; a second batch widens it to both. The representation and the elements, in training and in evaluation,
    leave it as it is, bit for bit; and it is the encoder's state, which another encoder loads."""
    designs, more = _drawn(family, 6, seed=41), _drawn(family, 5, seed=43)
    recorded, other = _recorded(designs, seed=42), _recorded(more, seed=44)
    first = sorted(recorded)[0]
    recorded[first] = _loud_and_not_finite(recorded[first])
    batch, second = _batch(designs, recorded), _batch(more, other)
    encoder = _encoder()
    columns = _N + 2
    empty = (torch.full((columns,), math.inf), torch.full((columns,), -math.inf))

    def held():
        return encoder.seen_lo.clone(), encoder.seen_hi.clone()

    def read_through(read, tags):
        for training in (True, False):
            encoder.train(training)
            encoder(read, tags)
            encoder.elements(read, tags)

    assert all(torch.equal(got, want) for got, want in zip(held(), empty))
    read_through(batch, tag_features(designs, family))
    assert all(torch.equal(got, want) for got, want in zip(held(), empty))
    encoder.widen(batch)
    lo, hi = _range_of(batch)
    assert torch.equal(encoder.seen_lo, lo) and torch.equal(encoder.seen_hi, hi)
    # The recording that is not finite is left out, and so is each number whose flag is 0: read, they would move it.
    assert float(encoder.seen_hi.max()) < 1e9
    everything = torch.cat([torch.cat([group.statistics, group.offset, group.log_scale], dim=1)
                            [group.finite] for group in batch.groups])
    assert bool((everything.amin(dim=0) < lo).any()), "no number whose flag is 0 lies below the range"
    encoder.widen(second)
    both = _range_of(batch, second)
    assert torch.equal(encoder.seen_lo, both[0]) and torch.equal(encoder.seen_hi, both[1])
    assert not (torch.equal(both[0], lo) and torch.equal(both[1], hi))
    read_through(second, tag_features(more, family))
    assert all(torch.equal(got, want) for got, want in zip(held(), both))
    loaded = _encoder(seed=3)
    loaded.load_state_dict(encoder.state_dict())
    assert torch.equal(loaded.seen_lo, both[0]) and torch.equal(loaded.seen_hi, both[1])


# ── the drive ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_the_drive_tracks_reach_the_representation(family):
    """The drive's tracks reach the representation: its gradient with respect to each driven recording's drive is not 0
    throughout."""
    designs = _drawn(family, 4, seed=16)
    batch = _batch(designs, _recorded(designs, seed=17))
    drives = [group.drive.clone().requires_grad_(True) for group in batch.groups]
    leafy = replace(batch, groups=tuple(replace(group, drive=drive) for group, drive in zip(batch.groups, drives)))
    representation, _ = _encoder()(leafy, tag_features(designs, family))
    representation.sum().backward()
    reached = 0
    for group, drive in zip(batch.groups, drives):
        driven = (designs.kind[group.row, group.slot] >= 0).any(dim=1)
        assert bool((drive.grad[driven].abs().sum(dim=(1, 2)) > 0).all())
        reached += int(driven.sum())
    assert reached >= 1


# ── the same bits ─────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("device, rows, reads", [("cpu", 16, 3), pytest.param("cuda", 64, 20, marks=pytest.mark.gpu)])
def test_the_same_batch_gives_the_same_bits(family, device, rows, reads):
    """The same batch gives the same bits, on the processor and on the card: each element is placed at its row and
    slot, written once, and the slots are summed in their order, so that nothing is added in an order of the device's
    own. Rows of up to thirty-two recordings read the same, their elements too, read again and again, from the batch
    and from copies of it: sixteen rows three times on the processor, and sixty-four rows twenty times on the card,
    where additions in an order of the card's own would show."""
    designs = _drawn(family, rows, seed=26)
    assert int(designs.present.sum(dim=1).max()) >= 16
    recorded = _recorded(designs, seed=27)
    encoder = _encoder(device=torch.device(device))
    tags = tag_features(designs, family)
    batch = _batch(designs, recorded, device=device)
    first, readable = encoder(batch, tags)
    elements = encoder.elements(batch, tags)
    for read in range(reads):
        again_batch = batch if read % 2 else _batch(designs, recorded, device=device)
        again, readable_again = encoder(again_batch, tags)
        assert torch.equal(_bits(again), _bits(first)) and torch.equal(readable_again, readable), read
        assert all(torch.equal(_bits(one), _bits(other))
                   for one, other in zip(encoder.elements(again_batch, tags), elements)), read


# ── several lengths read a launch ─────────────────────────────────────────────────────────────────────────────────────
# Lengths, in frames of 1 ms, from the learned part's shortest to the development family's longest, and the box they
# fill, in s.
_MIXED = (513, 1_000, 1_167, 2_154, 4_642, 10_000)
_MIXED_BOX = (0.513, 10.0)


def _summed_in_order(x: torch.Tensor, dim: int) -> torch.Tensor:
    """``x`` summed over ``dim`` one place at a time, in order."""
    places = x.unbind(dim)
    total = places[0]
    for place in places[1:]:
        total = total + place
    return total


def _per_length_reference(encoder: SetEncoder, batch: SetBatch, tags: torch.Tensor):
    """The reading of ``batch`` with each length read in launches of its own, one group at a time, as the encoder read
    a batch when its sets were first trained, frozen here as the reference the encoder's reading is held to: the
    representation, whether each row is readable, and each group's elements, NaN for a recording that is not finite.
    It reads the encoder's weights and buffers alone."""
    device = encoder.lo.device
    tags = tags.to(device=device, dtype=torch.float32)
    read = []
    for group in batch.groups:
        out = ~group.finite
        parts = []
        if encoder.learned:
            tracks = torch.cat([group.traces, group.drive], dim=1).masked_fill_(out[:, None, None], 0.0)
            coded = encoder.trace_branch(tracks)
            spectrum = torch.stft(tracks[:, 0], 1_024, 256, window=encoder.window, return_complex=True)
            heard = encoder.spectrogram_branch(torch.log1p(spectrum.abs()))
            parts += [coded.mean(dim=-1), coded.amax(dim=-1), heard.mean(dim=-1), heard.amax(dim=-1)]
        inputs = torch.cat([group.statistics, group.offset, group.log_scale], dim=1)
        inputs = inputs.masked_fill_(out[:, None], 0.0)
        scaled = (torch.minimum(torch.maximum(inputs, encoder.lo), encoder.hi) - encoder.mean) / encoder.std
        scaled = torch.where(encoder.is_flag, inputs, scaled)
        parts.append(scaled.masked_fill(encoder.flagged & (inputs.index_select(1, encoder.flag_index) == 0), 0.0))
        components = tags[group.row, group.slot]
        coded_tags = encoder.tag_network(components).masked_fill(~(components != 0).any(dim=-1, keepdim=True), 0.0)
        parts.append(_summed_in_order(coded_tags, dim=1))
        lo, hi = encoder.length_box
        placed_length = 0.0 if hi == lo else ((math.log(group.frames * encoder.frame_interval) - math.log(lo))
                                              / (math.log(hi) - math.log(lo)) - 0.5)
        parts.append(torch.full((int(out.shape[0]), 1), placed_length, dtype=torch.float32, device=device))
        read.append((group, encoder.element_network(torch.cat(parts, dim=1)), group.finite))
    rows, slots = int(tags.shape[0]), int(tags.shape[1])
    at = (torch.cat([group.row for group, _, _ in read]), torch.cat([group.slot for group, _, _ in read]))
    finite = torch.cat([finite for _, _, finite in read])
    element = torch.cat([element for _, element, _ in read])
    placed = torch.zeros((rows, slots, encoder.element_width), device=device).index_put(
        at, element.masked_fill(~finite[:, None], 0.0))
    held = torch.zeros((rows, slots), dtype=torch.bool, device=device).index_put(at, finite)
    count = held.sum(dim=1)
    some = count > 0
    counted = count.clamp(min=1).to(torch.float32)
    mean = _summed_in_order(placed, dim=1) / counted[:, None]
    largest = placed.masked_fill(~held[:, :, None], -math.inf).amax(dim=1).masked_fill(~some[:, None], 0.0)
    representation = encoder.final_network(torch.cat([mean, largest, torch.log(counted)[:, None]], dim=1))
    return representation, some, [element.masked_fill(~finite[:, None], math.nan) for _, element, finite in read]


def _mixed(family, rows: int, seed: int) -> tuple[Designs, dict]:
    """``rows`` designs drawn from ``family`` at the lengths ``_MIXED``, every one of them among the recordings, and
    the recordings, the first of 1,167 frames not finite."""
    designs = draw_designs(family, rows, torch.Generator().manual_seed(seed), _MIXED)
    recorded = _recorded(designs, seed=seed + 1)
    assert sorted({one.frames for one in recorded.values()}) == list(_MIXED)
    place = min(place for place, one in recorded.items() if one.frames == 1_167)
    recorded[place] = _not_finite(recorded[place])
    return designs, recorded


def _gradients(encoder: SetEncoder, representation: torch.Tensor) -> dict:
    """Each weight's gradient of one loss of ``representation``: its sum weighted by fixed draws."""
    weights = torch.randn(representation.shape, generator=torch.Generator().manual_seed(40))
    encoder.zero_grad()
    (representation * weights.to(representation.device)).sum().backward()
    return {name: parameter.grad.detach().clone() for name, parameter in encoder.named_parameters()}


def _gradients_close(got: dict, want: dict) -> None:
    """Every weight's gradient in ``got`` within 1e-4 of its norm in ``want``, and finite."""
    assert list(got) == list(want)
    for name, gradient in want.items():
        assert bool(torch.isfinite(got[name]).all()), name
        assert float((got[name] - gradient).norm()) <= 1e-4 * float(gradient.norm()), name


@contextlib.contextmanager
def _tf32_off(device: str):
    """On the card, TF32 off for the convolutions and the matrix products while held, and as it was after: the card's
    readings compared are float32 arithmetic, as the processor's are. Nothing on the processor."""
    if device != "cuda":
        yield
        return
    with warnings.catch_warnings():
        # torch names newer switches for these; the old ones still set what they set.
        warnings.filterwarnings("ignore", message="Please use the new API settings to control TF32")
        was = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Please use the new API settings to control TF32")
            torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = was


@contextlib.contextmanager
def _deterministic(device: str):
    """On the card, cuDNN's deterministic algorithms while held, as the trainer reads, and the settings as they were
    after. Nothing on the processor."""
    if device != "cuda":
        yield
        return
    was = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    try:
        yield
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = was


def test_a_batchs_lengths_are_read_in_runs_made_from_the_lengths_alone():
    """A batch's lengths are read in runs, ascending: each run takes the next length while it is at most 1 plus the
    waste times the run's shortest, by default the encoder's (``READ_WASTE``), and a length met twice is read once. The
    most a recording of some lengths is padded, read beside any of the others, is the longest a run that begins at its
    length reaches over its length, at its most among them; 1 where no two lengths share a run; and, in whole frames,
    that length and the length it is padded to."""
    assert set_encoder.read_buckets(_MIXED) == set_encoder.read_buckets(_MIXED, set_encoder.READ_WASTE)
    assert set_encoder.read_buckets([1_000, 1_400, 1_401, 600, 1_000], 0.4) == ((600,), (1_000, 1_400), (1_401,))
    assert set_encoder.read_buckets([10_000, 513], 20.0) == ((513, 10_000),)
    assert set_encoder.read_buckets([513, 1_000], 0.0) == ((513,), (1_000,))
    assert set_encoder.read_buckets([]) == ()
    assert set_encoder.read_padding([1_000, 1_300, 1_500, 1_800], 0.4) == pytest.approx(1_800 / 1_300)
    assert set_encoder.read_padding([1_000, 2_000], 0.4) == 1.0
    assert set_encoder.read_padding([]) == 1.0
    # The same in whole frames: the length padded most and the length it is padded to.
    assert set_encoder.most_padded([1_000, 1_300, 1_500, 1_800], 0.4) == (1_300, 1_800)
    assert set_encoder.most_padded([1_000, 1_100, 1_500], 0.4) == (1_100, 1_500)
    assert set_encoder.most_padded([1_000, 2_000], 0.4) == (1_000, 1_000)
    assert set_encoder.most_padded([]) == (1, 1)


@pytest.mark.parametrize("learned, waste", [(True, None), (True, 20.0), (False, None)])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_a_batch_read_in_buckets_equals_the_per_length_reading(family, monkeypatch, device, learned, waste):
    """A batch of recordings of 513, 1,000, 1,167, 2,154, 4,642 and 10,000 frames, one of 1,167 frames not finite, read
    with its lengths in runs, each run one launch of each layer over its recordings padded to its longest, gives what
    the per-length reading gives (``_per_length_reference``): with the learned part at the waste the encoder reads with
    and at one that reads every length in one run, the shortest padded nearly twentyfold, and without the learned part;
    the representation, the readable rows and the elements within 1e-5, on the processor and on the card (TF32 off),
    and every weight's gradient of one loss within 1e-4 of its norm."""
    if waste is not None:
        monkeypatch.setattr(set_encoder, "READ_WASTE", waste)
    runs = set_encoder.read_buckets(_MIXED)
    assert any(len(run) > 1 for run in runs) and (len(runs) == 1) == (waste is not None), runs
    designs, recorded = _mixed(family, 3, seed=41)
    tags = tag_features(designs, family)
    batch = _batch(designs, recorded, device=device)
    encoder = _encoder(device=torch.device(device), length_box=_MIXED_BOX, learned=learned)
    with _tf32_off(device):
        want, readable_want, elements_want = _per_length_reference(encoder, batch, tags)
        gradients_want = _gradients(encoder, want)
        got, readable = encoder(batch, tags)
        gradients = _gradients(encoder, got)
        elements = encoder.elements(batch, tags)
    assert torch.equal(readable, readable_want) and bool(readable.all())
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    assert sum(int(one.isnan().all(dim=1).sum()) for one in elements) == 1
    for one, other in zip(elements, elements_want, strict=True):
        torch.testing.assert_close(one, other, rtol=1e-5, atol=1e-5, equal_nan=True)
    _gradients_close(gradients, gradients_want)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_a_recording_reads_alike_alone_and_beside_longer_ones(development, family, monkeypatch, device):
    """A recording of 1,000 frames reads alike in a batch of its own length and in one run with two recordings of 10,000
    frames, padded to their length: its element within 1e-5, on the processor and on the card (TF32 off), so that the
    padding reaches no position it keeps. The run is one launch: the trace branch's first layer is handed the three
    recordings at 10,000 frames, once."""
    monkeypatch.setattr(set_encoder, "READ_WASTE", 9.0)
    assert set_encoder.read_buckets([1_000, 10_000]) == ((1_000, 10_000),)
    one = designs_of(development, [(None, 1_000)])
    designs = _stacked(one, designs_of(development, [(None, 10_000), ("tone", 10_000)]))
    recorded = _recorded(designs, seed=42)
    encoder = _encoder(device=torch.device(device), length_box=(1.0, 10.0))
    with _tf32_off(device):
        (alone,) = encoder.elements(_batch(one, {(0, 0): recorded[0, 0]}, device=device), tag_features(one, family))
        seen, hook = _inputs_to(encoder.trace_branch[0])
        longer, beside = encoder.elements(_batch(designs, recorded, device=device), tag_features(designs, family))
        hook.remove()
    assert [tuple(x.shape) for x in seen] == [(3, 1 + _ENTRIES, 10_000)]
    assert (longer.shape[0], beside.shape[0]) == (2, 1)
    torch.testing.assert_close(beside, alone, rtol=1e-5, atol=1e-5)


def test_the_spectrogram_is_reflected_at_each_recordings_own_end(development, family):
    """Two recordings of 1,000 frames, the second's last 600 frames another's than the first's, read in one run with a
    recording of 1,359 frames, padded to its length: the spectrogram the spectrogram branch is handed holds, at each
    window each recording keeps, what the per-length short-time Fourier transform gives (each end padded by half a
    window reflected from the recording itself, at its own end; the log of one plus each magnitude), within 1e-5, and
    0 at each window past its own. The run's recordings are in the batch's order."""
    assert set_encoder.read_buckets([1_000, 1_359]) == ((1_000, 1_359),)
    designs = _stacked(designs_of(development, [(None, 1_359)]), designs_of(development, [(None, 1_000)] * 2))
    recorded = _recorded(designs, seed=43)
    trace = recorded[1, 0].trace.clone()
    trace[400:] = torch.randn(600, generator=torch.Generator().manual_seed(44))
    recorded[1, 1] = SimpleNamespace(**{**vars(recorded[1, 1]), "trace": trace})
    encoder = _encoder(length_box=(1.0, 1.359))
    seen, hook = _inputs_to(encoder.spectrogram_branch[0])
    encoder(_batch(designs, recorded), tag_features(designs, family))
    hook.remove()
    (heard,) = seen
    assert tuple(heard.shape) == (3, 513, 1 + 1_359 // 256)
    for row, place in enumerate(((0, 0), (1, 0), (1, 1))):
        own = torch.stft(recorded[place].trace, 1_024, 256, window=torch.hann_window(1_024), return_complex=True)
        windows = own.shape[-1]
        torch.testing.assert_close(heard[row, :, :windows], torch.log1p(own.abs()), rtol=1e-5, atol=1e-5)
        assert not bool(heard[row, :, windows:].any()), place


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_a_bucketed_read_repeats_bit_for_bit(family, device):
    """A batch whose lengths are read in runs, padded, one recording not finite, gives the same bits read again, from
    the batch and from a copy of it: its representation, its readable rows, its elements and every weight's gradient
    of one loss; on the card under cuDNN's deterministic algorithms, as the trainer reads, so that a training resumed
    reads as the one that never stopped."""
    assert any(len(run) > 1 for run in set_encoder.read_buckets(_MIXED))
    designs, recorded = _mixed(family, 3, seed=41)
    tags = tag_features(designs, family)
    encoder = _encoder(device=torch.device(device), length_box=_MIXED_BOX)
    batch = _batch(designs, recorded, device=device)
    reads = []
    with _deterministic(device):
        for again in range(3):
            read = batch if again % 2 else _batch(designs, recorded, device=device)
            representation, readable = encoder(read, tags)
            reads.append((representation.detach(), readable, encoder.elements(read, tags),
                          _gradients(encoder, representation)))
    (representation, readable, elements, gradients), others = reads[0], reads[1:]
    for again, (other, other_readable, other_elements, other_gradients) in enumerate(others):
        assert torch.equal(_bits(other), _bits(representation)) and torch.equal(other_readable, readable), again
        assert all(torch.equal(_bits(one), _bits(two)) for one, two in zip(other_elements, elements, strict=True))
        assert all(torch.equal(_bits(other_gradients[name]), _bits(gradients[name])) for name in gradients), again


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_a_non_finite_recording_reaches_no_other_element_in_its_bucket(family, device):
    """A recording that is not finite (numbers NaN and infinite, its offset infinite, frames NaN) read in one run with
    recordings of its own length and of others reaches none of them: every other element of the batch is finite and
    what it is in the batch without that recording, within 1e-5, and so is every row's representation; and every
    weight's gradient of one loss is finite and what it is without it, within 1e-4 of its norm; on the processor and
    on the card (TF32 off)."""
    lengths = (1_000, 1_167, 1_359)
    assert set_encoder.read_buckets(lengths) == (lengths,)
    designs = draw_designs(family, 3, torch.Generator().manual_seed(45), lengths)
    recorded = _recorded(designs, seed=46)
    places = sorted(place for place, one in recorded.items() if one.frames == 1_167)
    assert len(places) >= 2 and {one.frames for one in recorded.values()} == set(lengths)
    spoiled = {**recorded, places[0]: _not_finite(recorded[places[0]])}
    without = {place: one for place, one in recorded.items() if place != places[0]}
    tags = tag_features(designs, family)
    encoder = _encoder(device=torch.device(device), length_box=(1.0, 1.359))
    with _tf32_off(device):
        got, readable = encoder(_batch(designs, spoiled, device=device), tags)
        gradients = _gradients(encoder, got)
        elements = encoder.elements(_batch(designs, spoiled, device=device), tags)
        want, readable_want = encoder(_batch(designs, without, device=device), tags)
        gradients_want = _gradients(encoder, want)
        elements_want = encoder.elements(_batch(designs, without, device=device), tags)
    assert torch.equal(readable, readable_want) and bool(readable.all())
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    for frames, one, other in zip(sorted(lengths, reverse=True), elements, elements_want, strict=True):
        if frames == 1_167:
            assert bool(one[0].isnan().all())
            one = one[1:]
        assert bool(torch.isfinite(one).all()), frames
        torch.testing.assert_close(one, other, rtol=1e-5, atol=1e-5)
    _gradients_close(gradients, gradients_want)


# ── the parts replaced ────────────────────────────────────────────────────────────────────────────────────────────────
# The generic set's numbers named as its columns name them, as a posterior read back names them; a value for each
# part, of the part's shape.
_SETS = (("numbers:generic", _N),)
_VALUES = {"response": torch.tensor(0.7), "drive": torch.tensor([0.3]), "spectrogram": torch.full((513,), 0.2),
           "numbers:generic": torch.full((_N,), 0.4), "offset_scale": torch.tensor([0.5, -0.5]),
           "tag": torch.full((32,), 0.1), "log_length": torch.tensor(0.25)}
# Where each part sits in what the element network is handed: the learned part's trace codes, then its spectrogram's,
# the numbers, the offset and the log scale, the tag and the length.
_LEARNED_CODES = 2 * 64 + 2 * 64
_SPANS = {"response": (0, 128), "drive": (0, 128), "spectrogram": (128, _LEARNED_CODES),
          "numbers:generic": (_LEARNED_CODES, _LEARNED_CODES + _N),
          "offset_scale": (_LEARNED_CODES + _N, _LEARNED_CODES + _N + 2),
          "tag": (_LEARNED_CODES + _N + 2, _LEARNED_CODES + _N + 34),
          "log_length": (_LEARNED_CODES + _N + 34, _LEARNED_CODES + _N + 35)}
_TWO_BOX = (1.0, 1.167)


def _two_lengths(development, *, spontaneous: bool = False) -> tuple[Designs, dict]:
    """Two rows of a recording of 1,000 frames and one of 1,167, read in one run, padded; a spontaneous recording and
    a tone in each (none but spontaneous ones when ``spontaneous``); the second row's recording of 1,167 frames not
    finite."""
    first = [(None, 1_000), (None if spontaneous else "tone", 1_167)]
    second = [(None if spontaneous else "tone", 1_000), (None, 1_167)]
    designs = _stacked(designs_of(development, first), designs_of(development, second))
    recorded = _recorded(designs, seed=47)
    recorded[1, 1] = _not_finite(recorded[1, 1])
    assert set_encoder.read_buckets([1_000, 1_167]) == ((1_000, 1_167),)
    return designs, recorded


def _in_read_order(designs: Designs, batch: SetBatch) -> SimpleNamespace:
    """Each recording of ``batch`` in the order the encoder reads them, a group after another: its frames, whether it
    is finite and whether it is under a condition."""
    frames = torch.cat([torch.full((int(group.finite.shape[0]),), group.frames) for group in batch.groups])
    finite = torch.cat([group.finite for group in batch.groups])
    driven = torch.cat([designs.condition[group.row, group.slot] >= 0 for group in batch.groups])
    return SimpleNamespace(frames=frames, finite=finite, driven=driven)


@pytest.mark.parametrize("learned", [True, False])
def test_no_part_replaced_reads_as_no_part_asked_for_bit_for_bit(family, learned):
    """With no part replaced, None or none named, a batch whose lengths are read alone and in padded runs, one recording
    not finite, reads as it does with no part asked for, bit for bit: its representation, its readable rows and its
    elements; and an encoder built with its numbers' parts named reads as one built without them."""
    designs, recorded = _mixed(family, 3, seed=41)
    tags = tag_features(designs, family)
    batch = _batch(designs, recorded)
    named = _encoder(length_box=_MIXED_BOX, learned=learned, sets=_SETS)
    plain = _encoder(length_box=_MIXED_BOX, learned=learned)
    today, readable = plain(batch, tags)
    elements = plain.elements(batch, tags)
    for encoder in (plain, named):
        for none in (None, {}):
            got, got_readable = encoder(batch, tags, replaced=none)
            assert torch.equal(_bits(got), _bits(today)) and torch.equal(got_readable, readable), none
            assert all(torch.equal(_bits(one), _bits(two))
                       for one, two in zip(encoder.elements(batch, tags, replaced=none), elements, strict=True))


def test_each_part_replaced_changes_only_what_reads_it(development, family):
    """Each part replaced changes only its own place in what the element network is handed, the value given there,
    and only for the recordings that read it: every finite recording, the tag only under a condition; a recording that
    is not finite reads as it did. The numbers enter as given where they are read, a number whose flag is down left 0;
    the offset, the log scale, the tag and the length as given. The numbers replaced leave the learned part's
    branches as they were, what each is handed bit for bit; the tag replaced leaves a batch of spontaneous recordings
    alone as it was, bit for bit."""
    designs, recorded = _two_lengths(development)
    tags = tag_features(designs, family)
    batch = _batch(designs, recorded)
    order = _in_read_order(designs, batch)
    encoder = _encoder(length_box=_TWO_BOX, sets=_SETS)
    seen, hook = _inputs_to(encoder.element_network)
    encoder(batch, tags)
    (base,) = seen
    for part, value in _VALUES.items():
        seen.clear()
        encoder(batch, tags, replaced={part: value})
        (got,) = seen
        lo, hi = _SPANS[part]
        changed = got != base
        assert not changed[:, :lo].any() and not changed[:, hi:].any(), part
        reads = order.finite & order.driven if part == "tag" else order.finite
        assert not changed[~reads].any() and bool(changed[reads][:, lo:hi].any(dim=1).all()), part
        if part in ("offset_scale", "tag", "log_length"):
            assert torch.equal(got[reads][:, lo:hi], value.reshape(1, -1).expand(int(reads.sum()), -1)), part
    hook.remove()

    # the numbers enter where they are read, a number whose flag is down left 0
    seen, hook = _inputs_to(encoder.element_network)
    encoder(batch, tags, replaced={"numbers:generic": _VALUES["numbers:generic"]})
    hook.remove()
    (got,) = seen
    lo, hi = _SPANS["numbers:generic"]
    for at, group in enumerate(batch.groups):
        first = sum(int(one.finite.shape[0]) for one in batch.groups[:at])
        _inputs, read = encoder.range_read(group)
        numbers = got[first:first + int(group.finite.shape[0]), lo:hi]
        assert torch.equal(numbers[read[:, :_N]], torch.full((int(read[:, :_N].sum()),), 0.4)), group.frames
        held = base[first:first + int(group.finite.shape[0]), lo:hi]
        assert torch.equal(numbers[~read[:, :_N]], held[~read[:, :_N]]), group.frames
        assert bool((held[group.finite[:, None] & ~read[:, :_N]] == 0).all()), group.frames

    # the numbers replaced: the learned part's branches handed what they were handed
    branches = (encoder.trace_branch[0], encoder.spectrogram_branch[0])
    for replaced in (None, {"numbers:generic": _VALUES["numbers:generic"]}):
        hooks = [_inputs_to(branch) for branch in branches]
        encoder(batch, tags, replaced=replaced)
        for _seen, one in hooks:
            one.remove()
        if replaced is None:
            want = [held for held, _one in hooks]
        else:
            assert all(torch.equal(_bits(a), _bits(b)) for (mine, _one), theirs in zip(hooks, want)
                       for a, b in zip(mine, theirs, strict=True))

    # the tag replaced: a batch of spontaneous recordings alone reads as it did
    alone, alone_recorded = _two_lengths(development, spontaneous=True)
    alone_tags = tag_features(alone, family)
    alone_batch = _batch(alone, alone_recorded)
    assert not bool((alone.condition >= 0).any())
    plain = encoder.elements(alone_batch, alone_tags)
    tagged = encoder.elements(alone_batch, alone_tags, replaced={"tag": _VALUES["tag"]})
    assert all(torch.equal(_bits(one), _bits(two)) for one, two in zip(tagged, plain, strict=True))


def test_a_replaced_part_enters_where_it_is_read_in_the_padded_reading(development, family):
    """In a run read padded, the response and the drive replaced enter the trace branch over each finite recording's
    own frames alone, the padding past them 0, and the spectrogram replaced enters the spectrogram branch over its own
    windows alone; the spectrogram is read off the recording's own trace whatever the response is replaced by, and the
    trace branch reads the recording's own tracks whatever the spectrogram is; a recording that is not finite is
    handed what it was. Nothing replaced moves the range the training read."""
    designs, recorded = _two_lengths(development)
    tags = tag_features(designs, family)
    batch = _batch(designs, recorded)
    order = _in_read_order(designs, batch)
    encoder = _encoder(length_box=_TWO_BOX, sets=_SETS)
    encoder.widen(batch)
    range_before = _bits(encoder.seen_lo).clone(), _bits(encoder.seen_hi).clone()

    def handed(replaced):
        hooks = [_inputs_to(branch) for branch in (encoder.trace_branch[0], encoder.spectrogram_branch[0])]
        encoder(batch, tags, replaced=replaced)
        for _seen, hook in hooks:
            hook.remove()
        (tracks,), (heard,) = (seen for seen, _hook in hooks)
        return tracks, heard

    base_tracks, base_heard = handed(None)
    assert base_tracks.shape == (4, 1 + _ENTRIES, 1_167)
    tracks, heard = handed({"response": _VALUES["response"], "drive": _VALUES["drive"]})
    assert torch.equal(_bits(heard), _bits(base_heard)), "the spectrogram reads the recording's own trace"
    only_heard_tracks, only_heard = handed({"spectrogram": _VALUES["spectrogram"]})
    assert torch.equal(_bits(only_heard_tracks), _bits(base_tracks)), "the trace branch reads its own tracks"
    for i, (frames, finite) in enumerate(zip(order.frames.tolist(), order.finite.tolist())):
        windows = 1 + frames // 256
        if not finite:
            assert torch.equal(tracks[i], base_tracks[i]) and torch.equal(only_heard[i], base_heard[i]), i
            continue
        assert bool((tracks[i, 0, :frames] == 0.7).all()) and bool((tracks[i, 1, :frames] == 0.3).all()), i
        assert not bool(tracks[i, :, frames:].any()), i
        assert bool((only_heard[i, :, :windows] == 0.2).all()) and not bool(only_heard[i, :, windows:].any()), i
    for part, value in _VALUES.items():
        encoder(batch, tags, replaced={part: value})
    assert torch.equal(_bits(encoder.seen_lo), range_before[0]) and torch.equal(_bits(encoder.seen_hi), range_before[1])


def test_a_part_that_cannot_be_replaced_is_refused(family):
    """The encoder lists the parts it reads, each with its shape: the learned part's response, drive and spectrogram,
    each chosen set's numbers when it was built with its numbers' parts named, the offset and the log scale, the tag
    and the length. A part it does not read, a value of another shape or one that is not finite is a ValueError naming
    it; so are parts whose numbers are not the encoder's."""
    designs, recorded = _mixed(family, 3, seed=41)
    tags = tag_features(designs, family)
    batch = _batch(designs, recorded)
    named = _encoder(length_box=_MIXED_BOX, sets=_SETS)
    assert named.parts == {"response": (), "drive": (_ENTRIES,), "spectrogram": (513,), "numbers:generic": (_N,),
                           "offset_scale": (2,), "tag": (32,), "log_length": ()}
    bare = _encoder(length_box=_MIXED_BOX, learned=False)
    assert bare.parts == {"offset_scale": (2,), "tag": (32,), "log_length": ()}
    for encoder, replaced, said in ((named, {"speed": torch.tensor(1.0)}, "'speed'"),
                                    (named, {"drive": torch.zeros(2)}, "'drive'"),
                                    (named, {"tag": torch.full((32,), math.nan)}, "'tag'"),
                                    (bare, {"response": torch.tensor(0.0)}, "'response'"),
                                    (bare, {"numbers:generic": torch.zeros(_N)}, "'numbers:generic'")):
        with pytest.raises(ValueError) as caught:
            encoder(batch, tags, replaced=replaced)
        assert said in str(caught.value), str(caught.value)
    with pytest.raises(ValueError) as caught:
        _encoder(length_box=_MIXED_BOX, sets=(("numbers:generic", _N - 1),))
    assert "generic" in str(caught.value), str(caught.value)


def test_a_set_chosen_twice_is_two_parts_named_by_their_turn(development, family):
    """A statistic set chosen twice, each choice its own numbers in the order chosen, as the trainer takes a set chosen
    again, is two parts: the first named by the set, the second by the set and its turn, ``numbers:generic#2``, their
    counts still the encoder's numbers in all. Each replaced changes only its own numbers in what the element network
    is handed, and only where they are read; counts that are not the encoder's numbers are still refused."""
    split = 20
    designs, recorded = _two_lengths(development)
    tags = tag_features(designs, family)
    batch = _batch(designs, recorded)
    encoder = _encoder(length_box=_TWO_BOX, learned=False,
                       sets=(("numbers:generic", split), ("numbers:generic#2", _N - split)))
    assert list(encoder.parts) == ["numbers:generic", "numbers:generic#2", "offset_scale", "tag", "log_length"]
    assert (encoder.parts["numbers:generic"], encoder.parts["numbers:generic#2"]) == ((split,), (_N - split,))
    reads = torch.cat([encoder.range_read(group)[1][:, :_N] & group.finite[:, None] for group in batch.groups])
    seen, hook = _inputs_to(encoder.element_network)
    encoder(batch, tags)
    (base,) = seen
    for part, (lo, hi) in (("numbers:generic", (0, split)), ("numbers:generic#2", (split, _N))):
        seen.clear()
        encoder(batch, tags, replaced={part: torch.full((hi - lo,), 0.4)})
        (got,) = seen
        changed = got != base
        assert not changed[:, :lo].any() and not changed[:, hi:].any(), part
        read = reads[:, lo:hi]
        assert bool(read.any()) and torch.equal(got[:, lo:hi][read], torch.full((int(read.sum()),), 0.4)), part
        assert torch.equal(got[:, lo:hi][~read], base[:, lo:hi][~read]), part
    hook.remove()
    with pytest.raises(ValueError) as caught:
        _encoder(length_box=_TWO_BOX, sets=(("numbers:generic", split), ("numbers:generic#2", _N - split - 1)))
    assert "generic" in str(caught.value), str(caught.value)


def test_each_parts_sums_are_over_the_recordings_that_read_it(development, family):
    """What each part's mean is taken over: for each part, the sum of each recording's value as it enters, over the
    recordings that read it, and their count, column by column: each finite recording's trace and drive averaged over
    its own frames and its spectrogram's magnitudes over its own windows; its scaled numbers where they are read, a
    number whose flag is down not counted; its offset and log scale; its coded tag under a condition alone; and its
    length placed in the box."""
    designs, recorded = _two_lengths(development)
    tags = tag_features(designs, family)
    batch = _batch(designs, recorded)
    encoder = _encoder(length_box=_TWO_BOX, sets=_SETS)
    sums = encoder.part_sums(batch, tags)
    assert list(sums) == list(encoder.parts)
    finite = [one for one in recorded.values() if one.finite]
    total, count = sums["response"]
    assert int(count) == len(finite) == 3
    torch.testing.assert_close(total, torch.tensor(sum(float(one.trace.double().mean()) for one in finite),
                                                   dtype=torch.float64), rtol=1e-6, atol=1e-6)
    total, count = sums["drive"]
    torch.testing.assert_close(total, sum(one.drive.double().mean(dim=-1) for one in finite), rtol=1e-5, atol=1e-6)
    total, count = sums["spectrogram"]
    window = torch.hann_window(1_024)
    want = sum(torch.log1p(torch.stft(one.trace, 1_024, 256, window=window, return_complex=True).abs()).mean(dim=-1)
               for one in finite)
    assert count.tolist() == [3] * 513
    torch.testing.assert_close(total, want.double(), rtol=1e-5, atol=1e-4)
    total, count = sums["numbers:generic"]
    read = torch.cat([encoder.range_read(group)[1][:, :_N] for group in batch.groups])
    assert torch.equal(count, read.sum(dim=0))
    total, count = sums["offset_scale"]
    assert count.tolist() == [3, 3]
    torch.testing.assert_close(total, torch.tensor([sum(one.offset for one in finite),
                                                    sum(one.log_scale for one in finite)], dtype=torch.float64),
                               rtol=1e-6, atol=1e-6)
    _total, count = sums["tag"]
    driven = [place for place, one in recorded.items() if one.finite and int(designs.condition[place]) >= 0]
    assert count.tolist() == [len(driven)] * 32 and len(driven) == 2
    total, count = sums["log_length"]
    lo, hi = _TWO_BOX
    placed = [(math.log(one.frames * _FRAME) - math.log(lo)) / (math.log(hi) - math.log(lo)) - 0.5 for one in finite]
    assert int(count) == 3 and float(total) == pytest.approx(sum(placed), abs=1e-6)


def _rebuilt(convolutions, change):
    """A builder of the branches as ``convolutions`` builds them, ``change`` made to each branch it builds."""
    def built(channels, widths, kernel, stride):
        return change(convolutions(channels, widths, kernel, stride), kernel)
    return built


def _activated_by_relu(branch, _kernel):
    return torch.nn.Sequential(*[torch.nn.ReLU() if isinstance(layer, torch.nn.GELU) else layer for layer in branch])


def _padded_by_reflection(branch, _kernel):
    for layer in branch:
        if isinstance(layer, torch.nn.Conv1d):
            layer.padding_mode = "reflect"
    return branch


def _spectrogram_strided(branch, kernel):
    for layer in branch:
        if isinstance(layer, torch.nn.Conv1d) and kernel == 3:
            layer.stride = (2,)
    return branch


@pytest.mark.parametrize("change, said", [
    (_activated_by_relu, "ReLU"),
    (_padded_by_reflection, "'reflect'"),
    (_spectrogram_strided, "stride 2"),
], ids=["not-a-gelu", "not-zero-padding", "spectrogram-strided"])
def test_the_padded_reading_reads_each_convolutions_own_geometry(monkeypatch, change, said):
    """The lengths a run read in one launch keeps after each layer of the trace branch are read from each
    convolution's own kernel, stride, padding and dilation: they are the lengths the layers give a recording read
    alone. A branch the padded reading cannot read is refused when the encoder is built, naming what disagrees: a
    convolution followed by something other than a GELU, a convolution padded otherwise than with zeros, and a
    spectrogram convolution that does not keep its input's length."""
    encoder = _encoder()
    for frames in (513, 1_000, 1_359, 10_000):
        x, lengths = torch.zeros((1, 1 + _ENTRIES, frames)), [frames]
        with torch.no_grad():
            for layer in encoder.trace_branch:
                x = layer(x)
                if isinstance(layer, torch.nn.Conv1d):
                    lengths.append(int(x.shape[-1]))
        assert encoder._lengths_of(frames) == lengths + [1 + frames // 256], frames
    monkeypatch.setattr(set_encoder, "convolutions", _rebuilt(set_encoder.convolutions, change))
    with pytest.raises(ValueError, match=re.escape(said)):
        _encoder()
    assert _encoder(learned=False).learned is False


# ── what is refused ───────────────────────────────────────────────────────────────────────────────────────────────────
def test_a_box_or_a_group_too_short_for_the_spectrogram_is_refused(family):
    """The learned part reads recordings of 513 frames or more: an encoder with it refuses a box of lengths whose
    shortest recording is 512 frames, naming the floor, among them one whose low end lies a hair above 512 frames,
    within the frame tolerance, which the grid of lengths counts as 512; it takes one from 513 frames, and one whose low
    end lies between 512 and 513 frames, whose shortest whole recording is 513; it refuses a group of 512 frames, in its
    representation and in its elements, naming both. Without the learned part both are read."""
    hair = 0.512 * (1 + 1e-12)
    assert [length_grid(Box(lo, 1.0, "log"), _FRAME)[0] for lo in (0.512, hair, 0.5125, 0.513)] == [512, 512, 513, 513]
    for lo in (0.512, hair):
        with pytest.raises(ValueError, match="513 frames or more.*holds recordings of 512 frames"):
            _encoder(length_box=(lo, 1.0))
    for box in ((0.513, 1.0), (0.5125, 1.0)):
        assert _encoder(length_box=box).length_box == box
    _encoder(length_box=(0.1, 1.0), learned=False)

    designs = draw_designs(family, 3, torch.Generator().manual_seed(20), (512, 1_000))
    batch, tags = _batch(designs, _recorded(designs, seed=21)), tag_features(designs, family)
    assert 512 in [group.frames for group in batch.groups]
    encoder = _encoder()
    for read in (encoder, encoder.elements):
        with pytest.raises(ValueError, match="513 frames or more.*a group of 512 frames"):
            read(batch, tags)
    representation, readable = _encoder(length_box=(0.5, 1.0), learned=False)(batch, tags)
    assert bool(torch.isfinite(representation).all()) and bool(readable.all())


def test_what_the_encoder_cannot_read_is_refused(family):
    """Each is a ValueError: a choice with nothing to read (no learned part and no numbers); a scaling of another width;
    flags of another count, a flag's place outside the numbers, and a number marked by one that is not a flag; a box of
    lengths that is not two finite lengths above 0, the shorter first; a frame interval that is not a finite number
    above 0; a group whose numbers or drive are of another width than the encoder's; and a scaling fitted with flags of
    another count than the numbers."""
    designs = _drawn(family, 2, seed=22)
    batch, tags = _batch(designs, _recorded(designs, seed=23)), tag_features(designs, family)
    encoder = _encoder()
    narrow = replace(batch, groups=tuple(replace(group, statistics=group.statistics[:, :-1]) for group in batch.groups))
    undriven = replace(batch, groups=tuple(replace(group, drive=group.drive[:, :0]) for group in batch.groups))
    cases = [
        (lambda: _encoder(_wide(0), n_numbers=0, flags=(), learned=False), "nothing to read"),
        (lambda: _encoder(_wide(_N - 1)), "holds 74 columns; an encoder of 73 numbers reads 75"),
        (lambda: _encoder(flags=_FLAGS[:-1]), "one whole number for each of the 73 numbers"),
        (lambda: _encoder(flags=(73,) + _FLAGS[1:]), "Number 0's flag is 73"),
        (lambda: _encoder(flags=(-1, 0) + _FLAGS[2:]), "marked by number 0, which is not a flag"),
        (lambda: _encoder(length_box=(1.0, 0.6)), "the shorter first"),
        (lambda: _encoder(length_box=(0.0, 1.0), learned=False), "the shorter first"),
        (lambda: _encoder(length_box=(0.6, math.inf)), "the shorter first"),
        (lambda: _encoder(frame_interval=0.0), "frame interval is a finite number above 0"),
        (lambda: _encoder(frame_interval=math.nan), "frame interval is a finite number above 0"),
        (lambda: encoder.elements(narrow, tags), "reads 73 numbers.*holds 72"),
        (lambda: encoder(undriven, tags), "drive at 1 entry point.*holds 73 numbers and a drive at 0"),
        (lambda: fit_set_scaling(batch, _FLAGS[:-1]), "each of 72 numbers.*hold 73"),
    ]
    for make, message in cases:
        with pytest.raises(ValueError, match=message):
            make()


def test_tags_of_another_shape_than_the_batch_and_the_encoder_are_refused(family):
    """The tags are read against the batch's designs and the encoder's tag: tags of another count of rows, slots or
    components than the designs', or of another width than the encoder's tag, and tags that are not a tensor, are
    refused by the representation and by the elements alike, naming the shape wanted and the one given."""
    designs = _drawn(family, 3, seed=35)
    batch, tags = _batch(designs, _recorded(designs, seed=36)), tag_features(designs, family)
    wanted = re.escape(str(tuple(tags.shape)))
    encoder = _encoder()
    for wrong in (tags[:-1], tags[:, :-1], torch.cat([tags, tags[:, :1]], dim=1), tags[:, :, :1], tags[..., :-1],
                  tags[None], tags.numpy()):
        given = re.escape(str(tuple(wrong.shape)) if isinstance(wrong, torch.Tensor) else type(wrong).__name__)
        for read in (encoder, encoder.elements):
            with pytest.raises(ValueError, match=f"{wanted}; got {given}"):
                read(batch, wrong)


def test_a_batch_without_its_designs_is_refused_naming_them(family):
    """A batch handed in without its designs (as the scaling's fit takes one, reading none) is refused by the
    representation and by the elements alike, naming the designs the tags are read against, rather than failing on an
    attribute of nothing."""
    designs = _drawn(family, 3, seed=35)
    batch, tags = _batch(designs, _recorded(designs, seed=36)), tag_features(designs, family)
    bare = replace(batch, designs=None)
    encoder = _encoder()
    for read in (encoder, encoder.elements):
        with pytest.raises(ValueError, match="designs.*got None"):
            read(bare, tags)


def test_a_group_whose_length_is_not_its_traces_or_its_drives_is_refused(family):
    """A group's length is its traces' and its drive's: a group whose frames are not its traces' length, or its
    drive's, is refused by the representation and by the elements alike, with the learned part and without, naming the
    three lengths."""
    designs = _drawn(family, 2, seed=37)
    batch, tags = _batch(designs, _recorded(designs, seed=38)), tag_features(designs, family)
    group = batch.groups[0]
    n = group.frames
    assert n - 1 >= FEWEST_LEARNED_FRAMES
    cases = [(replace(group, frames=n - 1), (n - 1, n, n)),
             (replace(group, traces=group.traces[..., :-1]), (n, n - 1, n)),
             (replace(group, drive=group.drive[..., :-1]), (n, n, n - 1))]
    for learned in (True, False):
        encoder = _encoder(learned=learned)
        for wrong, (frames, traces, drive) in cases:
            broken = replace(batch, groups=(wrong,) + batch.groups[1:])
            for read in (encoder, encoder.elements):
                with pytest.raises(ValueError, match=f"{frames:,} frames holds traces of {traces:,} frames and a drive "
                                                     f"of {drive:,}"):
                    read(broken, tags)


def test_a_group_of_another_count_of_variables_than_one_is_refused(family):
    """The encoder reads recordings of one variable: a group whose traces lie on a variables axis of two, or on none, is
    refused by the representation, the elements and the part sums alike, with the learned part and without, naming the
    traces' shape."""
    designs = _drawn(family, 2, seed=37)
    batch, tags = _batch(designs, _recorded(designs, seed=38)), tag_features(designs, family)
    group = batch.groups[0]
    for traces in (group.traces.expand(-1, 2, -1), group.traces[:, 0]):
        broken = replace(batch, groups=(replace(group, traces=traces),) + batch.groups[1:])
        for learned in (True, False):
            encoder = _encoder(learned=learned)
            for read in (encoder, encoder.elements, encoder.part_sums):
                with pytest.raises(ValueError, match=re.escape(f"one variable, each trace (1, frames); a group holds "
                                                               f"traces of {tuple(traces.shape)}")):
                    read(broken, tags)


# ── an encoder of one variable, as it was built ──────────────────────────────────────────────────────────────────────
#: The state of ``_encoder(seed=0)`` (learned) and of ``_encoder(seed=0, learned=False)``, each entry's name and shape in
#: the state's order, and one sha256 over every entry's name, dtype, element count and bytes in that order, read off an
#: encoder built on the processor before an encoder read several variables.
_ONE_VARIABLE_STATE = {
    True: ([("lo", (75,)), ("hi", (75,)), ("mean", (75,)), ("std", (75,)), ("seen_lo", (75,)), ("seen_hi", (75,)),
            ("trace_branch.0.weight", (16, 2, 9)), ("trace_branch.0.bias", (16,)),
            ("trace_branch.2.weight", (32, 16, 9)), ("trace_branch.2.bias", (32,)),
            ("trace_branch.4.weight", (64, 32, 9)), ("trace_branch.4.bias", (64,)),
            ("trace_branch.6.weight", (64, 64, 9)), ("trace_branch.6.bias", (64,)),
            ("trace_branch.8.weight", (64, 64, 9)), ("trace_branch.8.bias", (64,)),
            ("trace_branch.10.weight", (64, 64, 9)), ("trace_branch.10.bias", (64,)),
            ("spectrogram_branch.0.weight", (128, 513, 3)), ("spectrogram_branch.0.bias", (128,)),
            ("spectrogram_branch.2.weight", (64, 128, 3)), ("spectrogram_branch.2.bias", (64,)),
            ("spectrogram_branch.4.weight", (64, 64, 3)), ("spectrogram_branch.4.bias", (64,)),
            ("tag_network.0.weight", (32, 7)), ("tag_network.0.bias", (32,)), ("tag_network.2.weight", (32, 32)),
            ("tag_network.2.bias", (32,)), ("element_network.0.weight", (128, 364)),
            ("element_network.0.bias", (128,)), ("element_network.2.weight", (64, 128)),
            ("element_network.2.bias", (64,)), ("final_network.0.weight", (128, 129)),
            ("final_network.0.bias", (128,)), ("final_network.2.weight", (24, 128)), ("final_network.2.bias", (24,))],
           "c3fd4de23c4c725d529113a57db496808e18fd9df22d1f17fda9d756ccb43a73"),
    False: ([("lo", (75,)), ("hi", (75,)), ("mean", (75,)), ("std", (75,)), ("seen_lo", (75,)), ("seen_hi", (75,)),
             ("tag_network.0.weight", (32, 7)), ("tag_network.0.bias", (32,)), ("tag_network.2.weight", (32, 32)),
             ("tag_network.2.bias", (32,)), ("element_network.0.weight", (128, 108)),
             ("element_network.0.bias", (128,)), ("element_network.2.weight", (64, 128)),
             ("element_network.2.bias", (64,)), ("final_network.0.weight", (128, 129)),
             ("final_network.0.bias", (128,)), ("final_network.2.weight", (24, 128)), ("final_network.2.bias", (24,))],
            "8416fe9ca0c68292d108782d20c37bdc0d3952fe08f8029499ddb15677a16241"),
}


def _state_digest(module: torch.nn.Module) -> str:
    """One sha256 over every entry of ``module``'s state, in its order: its name, dtype, element count and bytes."""
    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        flat = value.detach().to("cpu").contiguous()
        data = flat.to(torch.uint8) if flat.dtype == torch.bool else flat
        digest.update(f"{name}|{flat.dtype}|{flat.numel()}|".encode("utf-8"))
        digest.update(data.numpy().tobytes())
    return digest.hexdigest()


@pytest.mark.parametrize("learned", [True, False])
def test_an_encoder_of_one_variable_builds_the_same_layers_and_initial_weights_as_before(learned):
    """An encoder of one variable, built on the processor at seed 0, with the learned part and without, holds the state
    an encoder held before several variables were read: each entry's name and shape, in order, and its bytes (a digest
    frozen here); its scaling of its numbers, its offset and its log scale, 75 columns, no presence flag among them; and
    the offset's and the log scale's flags none. Built with its numbers' part named, it holds the same state."""
    names, digest = _ONE_VARIABLE_STATE[learned]
    for given in ({}, {"sets": (("numbers:generic", _N),)}, {"n_variables": 1, "variables": ("x",)}):
        encoder = _encoder(seed=0, learned=learned, **given)
        assert [(name, tuple(value.shape)) for name, value in encoder.state_dict().items()] == names, given
        assert _state_digest(encoder) == digest, given
        assert encoder.n_variables == 1 and "presence" not in encoder.parts, given
        assert encoder.flag_index[_N:].tolist() == [_N, _N + 1] and not bool(encoder.flagged[_N:].any()), given


# ── several variables ────────────────────────────────────────────────────────────────────────────────────────────────
# x and p, the development experiment of two variables', its numbers laid out as the statistic sets lay out the generic
# set read on each and the between set on the pair: x's 73, p's 73, the pair's 19, then the two presence flags.
_TWO = ("x", "p")
_PAIRED = statistic_sets.columns_of((_GENERIC, statistic_sets.choose("between")), _TWO)
_W = _PAIRED.width


def _spans(columns) -> dict:
    """Each numbers' part of ``columns``, its first place and the place past its last."""
    spans, first = {}, 0
    for part, count in columns.parts:
        spans[part] = (first, first + count)
        first += count
    return spans


_SPANS_TWO = _spans(_PAIRED)
# p's places among the inputs: its numbers, the pair's, its offset and its log scale (its presence flag is no input of
# its own: it is read off the variables a recording keeps).
_P_PLACES = (list(range(*_SPANS_TWO["numbers:generic@p"])) + list(range(*_SPANS_TWO["numbers:between@x-p"]))
             + [_W + 1, _W + 3])
_PRESENCE = list(range(*_SPANS_TWO["presence"]))


@pytest.fixture(scope="module")
def development_two():
    """The hair bundle's development experiment of two variables: x always kept, p in half the designs."""
    return read_experiment(config.experiments_folder(_MODEL) / "development-two.json")


def _drive_of(designs: Designs, row: int, slot: int, frames: int) -> torch.Tensor:
    """A recording's drive as ``_recorded`` makes it: its condition's sines over the family's largest amplitude."""
    t = torch.arange(frames, dtype=torch.float64) * _FRAME
    drive = torch.zeros((_ENTRIES, frames), dtype=torch.float64)
    for kind, entry, settings in zip(designs.kind[row, slot].tolist(), designs.entry[row, slot].tolist(),
                                     designs.settings[row, slot].tolist()):
        if kind >= 0:
            amp, freq, phase, offset = settings
            drive[entry] += (amp * torch.sin(2 * math.pi * freq * t + phase) + offset) / _AMPLITUDE
    return drive.float()


def _numbers_two(generator: torch.Generator, kept: torch.Tensor) -> torch.Tensor:
    """The numbers of one recording of x and p, made up as the set simulation call lays them out: each flag 0 or 1,
    each number it marks 0 where it is 0 and about 2 where it is 1, every other number about 2; a hidden variable's
    numbers 0, the pair's 0 unless both are kept; the presence flags the variables kept."""
    values = 2.0 + torch.randn(_W, generator=generator)
    for place, flag in enumerate(_PAIRED.flags):
        if flag == place:
            values[place] = float(torch.rand(1, generator=generator) < 0.5)
    for v, name in enumerate(_TWO):
        if not bool(kept[v]):
            values[slice(*_SPANS_TWO[f"numbers:generic@{name}"])] = 0.0
    if not bool(kept.all()):
        values[slice(*_SPANS_TWO["numbers:between@x-p"])] = 0.0
    values[_PRESENCE] = kept.float()
    for place, flag in enumerate(_PAIRED.flags):
        if flag >= 0 and flag != place and values[flag] == 0:
            values[place] = 0.0
    return values


def _recorded_two(designs: Designs, seed: int) -> dict:
    """A made-up recording of x and p for each present slot of ``designs``, as the set simulation call reduces one: its
    traces, standard normal; its drive (``_drive_of``); its numbers (``_numbers_two``); its offsets and log scales,
    one a variable; the variables its row keeps, a hidden one's trace, offset and log scale 0; and finite."""
    generator = torch.Generator().manual_seed(seed)
    made = {}
    for row, slot in designs.present.nonzero().tolist():
        frames, kept = int(designs.frames[row, slot]), designs.kept[row].clone()
        traces = torch.randn((2, frames), generator=generator)
        offset, log_scale = torch.randn(2, generator=generator), torch.randn(2, generator=generator)
        numbers = _numbers_two(generator, kept)
        traces[~kept], offset[~kept], log_scale[~kept] = 0.0, 0.0, 0.0
        made[row, slot] = SimpleNamespace(frames=frames, traces=traces, drive=_drive_of(designs, row, slot, frames),
                                          numbers=numbers, offset=offset, log_scale=log_scale, kept=kept, finite=True)
    return made


def _hidden_noised(recorded: dict, seed: int) -> dict:
    """``recorded`` with every value of a variable its recording hides replaced by noise, some of it not a number or
    infinite: p's trace, its numbers, the pair's, its offset, its log scale and its presence flag."""
    generator = torch.Generator().manual_seed(seed)
    noised = {}
    for place, one in recorded.items():
        if bool(one.kept[1]):
            noised[place] = one
            continue
        traces, numbers = one.traces.clone(), one.numbers.clone()
        traces[1] = 3.0 * torch.randn(one.frames, generator=generator)
        traces[1, [0, one.frames // 2]] = math.nan
        noise = 5.0 * torch.randn(_W, generator=generator)
        for part in ("numbers:generic@p", "numbers:between@x-p"):
            numbers[slice(*_SPANS_TWO[part])] = noise[slice(*_SPANS_TWO[part])]
        numbers[_SPANS_TWO["numbers:generic@p"][0]] = math.inf
        numbers[_PRESENCE[1]] = 0.7
        noised[place] = SimpleNamespace(**{**vars(one), "traces": traces, "numbers": numbers,
                                           "offset": torch.tensor([float(one.offset[0]), math.inf]),
                                           "log_scale": torch.tensor([float(one.log_scale[0]), math.nan])})
    return noised


def _batch_two(designs: Designs, recorded: dict, *, device=_CPU) -> SetBatch:
    """The recordings of x and p ``recorded`` laid out as the set simulation call lays out a batch (``_batch``), each
    one's traces, offsets and log scales on a variables axis of two, the variables its row keeps beside them."""
    groups = []
    for frames in sorted({one.frames for one in recorded.values()}, reverse=True):
        places = sorted(place for place, one in recorded.items() if one.frames == frames)
        ones = [recorded[place] for place in places]
        groups.append(SetGroup(
            frames=frames, row=torch.tensor([row for row, _slot in places], dtype=torch.int64, device=device),
            slot=torch.tensor([slot for _row, slot in places], dtype=torch.int64, device=device),
            traces=torch.stack([one.traces for one in ones]).to(device),
            drive=torch.stack([one.drive for one in ones]).to(device),
            statistics=torch.stack([one.numbers for one in ones]).to(device),
            offset=torch.stack([one.offset for one in ones]).float().to(device),
            log_scale=torch.stack([one.log_scale for one in ones]).float().to(device),
            kept=torch.stack([one.kept for one in ones]).to(device),
            finite=torch.tensor([one.finite for one in ones], dtype=torch.bool, device=device)))
    return SetBatch(groups=tuple(groups), designs=designs, rows=int(designs.present.shape[0]))


def _only_keeping_p(batch: SetBatch) -> SetBatch:
    """``batch`` with its recordings that hide p left out."""
    groups = []
    for group in batch.groups:
        at = group.kept[:, 1].nonzero().flatten()
        groups.append(SetGroup(frames=group.frames, **{name: getattr(group, name).index_select(0, at)
                                                       for name in GROUP_FIELDS}))
    return replace(batch, groups=tuple(groups))


def _encoder_two(scaling: Scaling | None = None, *, seed: int = 0, device=_CPU, **given) -> SetEncoder:
    """An encoder of x and p (``_encoder``'s, of ``_PAIRED``'s numbers, flags and parts), its weights drawn under
    ``seed`` on the processor and moved to ``device``; its scaling ``_wide``'s unless one is given."""
    arguments = dict(n_numbers=_W, scaling=_wide(_W + 2) if scaling is None else scaling, flags=_PAIRED.flags,
                     n_entries=_ENTRIES, n_tag=_TAG, n_params=_PARAMS, length_box=_BOX, frame_interval=_FRAME,
                     sets=_PAIRED.parts, n_variables=2, variables=_TWO)
    arguments.update(given)
    with rng.seeded(seed, _CPU):
        return SetEncoder(**arguments).to(device)


def _scaling_two(batch: SetBatch) -> Scaling:
    return fit_set_scaling(batch, _PAIRED.flags, sets=_PAIRED.parts, variables=_TWO)


def _mixed_two(development_two, rows: int, seed: int, grid=(600, 700, 1_000)) -> Designs:
    """``rows`` designs of the development experiment of two variables drawn at ``grid``, some rows hiding p and some
    keeping it."""
    designs = draw_designs(development_two.family, rows, torch.Generator().manual_seed(seed), grid)
    hides = ~designs.kept[:, 1]
    assert bool(hides.any()) and not bool(hides.all()) and bool(designs.kept[:, 0].all()), designs.kept
    return designs


def test_an_encoder_of_two_variables_reads_each_variables_trace_and_spectrogram_as_channels_of_its_own(
        development_two):
    """An encoder of x and p: its trace branch reads three channels, x's trace, p's, then the drive's one track; its
    spectrogram branch 1,026, x's 513 bins then p's; its scaling 167 numbers and two offsets and two log scales; and
    each branch is handed, bit for bit, each variable's own trace, and the log of one plus the magnitudes of each
    variable's own spectrogram, stacked."""
    family = development_two.family
    designs = draw_designs(family, 3, torch.Generator().manual_seed(51), (1_000,))
    designs = replace(designs, kept=torch.ones_like(designs.kept))
    batch, tags = _batch_two(designs, _recorded_two(designs, seed=52)), tag_features(designs, family)
    encoder = _encoder_two(seed=53)
    assert (encoder.n_variables, encoder.variables, encoder.n_numbers) == (2, _TWO, _W)
    assert _shapes(encoder.trace_branch, torch.nn.Conv1d)[0] == (3, 16, 9, 4, 4)
    assert _shapes(encoder.spectrogram_branch, torch.nn.Conv1d)[0] == (1_026, 128, 3, 1, 1)
    assert tuple(encoder.lo.shape) == (_W + 4,)
    assert _shapes(encoder.element_network, torch.nn.Linear)[0] == (_W + 4 + 32 + 1 + 2 * 64 + 2 * 64, 128)
    hooks = [_inputs_to(branch) for branch in (encoder.trace_branch, encoder.spectrogram_branch)]
    encoder(batch, tags)
    (group,) = batch.groups
    spectra = [torch.log1p(torch.stft(group.traces[:, v], 1024, 256, window=torch.hann_window(1024),
                                      return_complex=True).abs()) for v in range(2)]
    for (seen, hook), expected in zip(hooks, (torch.cat([group.traces, group.drive], dim=1), torch.cat(spectra, 1))):
        hook.remove()
        assert torch.equal(seen[0], expected)


def test_what_a_hidden_variable_was_simulated_as_changes_nothing_the_encoder_gives(development_two):
    """Rows read with p hidden, every value they hold of p replaced by noise, some of it not a number or infinite, read
    as the rows the set simulation call lays out, p's values 0: the representation, whether each row reads, the
    elements, the range the training read once widened and each part's sums and counts, bit for bit, with the learned
    part and without, the batch's lengths read alone and padded."""
    family = development_two.family
    designs = _mixed_two(development_two, 6, seed=61)
    recorded = _recorded_two(designs, seed=62)
    clean, noisy = _batch_two(designs, recorded), _batch_two(designs, _hidden_noised(recorded, seed=63))
    assert any(not torch.equal(one.statistics, two.statistics) for one, two in zip(clean.groups, noisy.groups))
    assert set_encoder.read_buckets([group.frames for group in clean.groups]) == ((600, 700), (1_000,))
    tags = tag_features(designs, family)
    scaling = _scaling_two(clean)
    for learned in (True, False):
        got = []
        for batch in (clean, noisy):
            encoder = _encoder_two(scaling, seed=64, learned=learned)
            representation, readable = encoder(batch, tags)
            elements = torch.cat(encoder.elements(batch, tags))
            sums = encoder.part_sums(batch, tags)
            encoder.widen(batch)
            got.append([representation, readable, elements, encoder.seen_lo, encoder.seen_hi]
                       + [value for total, count in sums.values() for value in (total, count)])
        assert bool(torch.isfinite(got[0][0]).all()) and bool(got[0][1].all())
        assert all(torch.equal(_bits(one) if one.dtype == torch.float32 else one,
                               _bits(two) if two.dtype == torch.float32 else two)
                   for one, two in zip(*got, strict=True)), learned


def test_a_hidden_variable_never_enters_its_scaling_or_the_range_read(development_two):
    """The scaling of a batch of x and p is the same, bit for bit, whatever a recording holds of p where it hides it,
    noise not a number among it; each of p's inputs, its numbers, the pair's, its offset and its log scale, is fitted
    over the recordings that keep p alone, as a batch of those alone fits it; and the range the training read never
    reads an input of p where p is hidden, so that it widens as those recordings alone widen it."""
    designs = _mixed_two(development_two, 8, seed=71)
    recorded = _recorded_two(designs, seed=72)
    clean, noisy = _batch_two(designs, recorded), _batch_two(designs, _hidden_noised(recorded, seed=73))
    keeping = _only_keeping_p(clean)
    scalings = [_scaling_two(batch) for batch in (clean, noisy, keeping)]
    for name in ("lo", "hi", "mean", "std"):
        assert torch.equal(getattr(scalings[0], name), getattr(scalings[1], name)), name
        assert torch.equal(getattr(scalings[0], name)[_P_PLACES], getattr(scalings[2], name)[_P_PLACES]), name
    assert not torch.equal(scalings[0].mean[_P_PLACES], torch.zeros(len(_P_PLACES)))
    encoder = _encoder_two(scalings[0])
    for group in noisy.groups:
        _inputs, read = encoder.range_read(group)
        hides = ~group.kept[:, 1]
        assert not bool(read[hides][:, _P_PLACES].any())
        assert bool(read[~hides][:, [_W + 1, _W + 3]].all())
    seen = []
    for batch in (clean, noisy, keeping):
        encoder = _encoder_two(scalings[0])
        encoder.widen(batch)
        seen.append((encoder.seen_lo, encoder.seen_hi))
    assert torch.equal(seen[0][0], seen[1][0]) and torch.equal(seen[0][1], seen[1][1])
    assert torch.equal(seen[0][0][_P_PLACES], seen[2][0][_P_PLACES])
    assert torch.equal(seen[0][1][_P_PLACES], seen[2][1][_P_PLACES])


def test_each_variables_offset_and_log_scale_are_scaled_by_their_own_columns(development_two):
    """The scaling of x and p holds x's offset, p's, then x's log scale and p's, a column each, each fitted over the
    finite recordings that keep its variable (its flag p's presence flag, or x's), clipped at its 0.1 and 99.9
    percentiles in double precision and standardised by its clipped mean and deviation; and each enters the element
    scaled by its own column, 0 where its variable is hidden; where p is hidden, each of its numbers, the pair's and
    its presence flag enters the element as exactly 0."""
    family = development_two.family
    designs = _mixed_two(development_two, 8, seed=81)
    recorded = _recorded_two(designs, seed=82)
    offset_by, log_by = (torch.tensor([3.0, 0.1]), torch.tensor([100.0, -5.0])), (torch.tensor([0.5, 2.0]),
                                                                                   torch.tensor([2.0, -1.0]))
    shifted = {place: SimpleNamespace(**{**vars(one),
                                         "offset": torch.where(one.kept, one.offset * offset_by[0] + offset_by[1], 0.0),
                                         "log_scale": torch.where(one.kept, one.log_scale * log_by[0] + log_by[1], 0.0)})
               for place, one in recorded.items()}
    batch, tags = _batch_two(designs, shifted), tag_features(designs, family)
    scaling = _scaling_two(batch)
    assert tuple(scaling.mean.shape) == (_W + 4,)
    encoder = _encoder_two(scaling, learned=False)
    assert encoder.flag_index[_W:].tolist() == _PRESENCE * 2 and bool(encoder.flagged[_W:].all())
    kept = torch.cat([group.kept for group in batch.groups])
    for v, (offset, log_scale) in enumerate(((_W, _W + 2), (_W + 1, _W + 3))):
        for column, field in ((offset, "offset"), (log_scale, "log_scale")):
            values = torch.cat([getattr(group, field)[:, v] for group in batch.groups])[kept[:, v]]
            data = values.numpy().astype(np.float64)
            lo, hi = np.percentile(data, (0.1, 99.9))
            clipped = np.clip(data, lo, hi)
            deviation = clipped.std()
            want = torch.tensor([lo, hi, clipped.mean(), deviation if deviation > 0 else 1.0]).float()
            got = torch.stack([scaling.lo[column], scaling.hi[column], scaling.mean[column], scaling.std[column]])
            assert torch.equal(got, want), (v, field)
    seen, hook = _inputs_to(encoder.element_network)
    encoder(batch, tags)
    hook.remove()
    (handed,) = seen
    assert bool((handed[~kept[:, 1]][:, _P_PLACES + [_PRESENCE[1]]] == 0).all())
    inputs = torch.cat([torch.cat([group.offset, group.log_scale], dim=1) for group in batch.groups])
    columns = slice(_W, _W + 4)
    scaled = (torch.minimum(torch.maximum(inputs, scaling.lo[columns]), scaling.hi[columns])
              - scaling.mean[columns]) / scaling.std[columns]
    want = torch.where(kept.repeat(1, 2), scaled, 0.0)
    assert torch.equal(handed[:, columns], want)
    assert bool((handed[:, [_W + 1, _W + 3]][~kept[:, 1]] == 0).all())


def test_the_parts_of_two_variables_name_each_variable_and_one_part_replaces_all_of_a_variable(development_two):
    """An encoder of x and p names, in the order an element joins them: each variable's response, the drive, each
    variable's spectrogram, each numbers' part as the columns name it, each variable's offset and log scale, the tag,
    the length; then one part a variable, all of it: its response, its spectrogram, its numbers, the pair's and its
    offset and log scale. A variable's part replaced reads, bit for bit, as each of its own replaced by its pieces,
    changes no row that hides it, and sums as its own; named beside one of its own it is refused."""
    family = development_two.family
    designs = _mixed_two(development_two, 6, seed=91)
    batch, tags = _batch_two(designs, _recorded_two(designs, seed=92)), tag_features(designs, family)
    encoder = _encoder_two(_scaling_two(batch), seed=93)
    whole = 1 + 513 + 73 + 19 + 2
    assert encoder.parts == {
        "response:x": (), "response:p": (), "drive": (_ENTRIES,), "spectrogram:x": (513,), "spectrogram:p": (513,),
        "numbers:generic@x": (73,), "numbers:generic@p": (73,), "numbers:between@x-p": (19,), "presence": (2,),
        "offset_scale@x": (2,), "offset_scale@p": (2,), "tag": (32,), "log_length": (), "variable:x": (whole,),
        "variable:p": (whole,)}
    assert list(encoder.parts)[:5] == ["response:x", "response:p", "drive", "spectrogram:x", "spectrogram:p"]
    assert list(encoder.parts)[-2:] == ["variable:x", "variable:p"]
    sums = encoder.part_sums(batch, tags)
    today, readable = encoder(batch, tags)
    hides = ~designs.kept[:, 1]
    for name in _TWO:
        own = [f"response:{name}", f"spectrogram:{name}", f"numbers:generic@{name}", "numbers:between@x-p",
               f"offset_scale@{name}"]
        value = torch.linspace(-0.9, 0.9, whole)
        pieces = dict(zip(own, value.split([1, 513, 73, 19, 2])))
        pieces[f"response:{name}"] = pieces[f"response:{name}"].reshape(())
        whole_replaced, _ = encoder(batch, tags, replaced={f"variable:{name}": value})
        each_replaced, _ = encoder(batch, tags, replaced=pieces)
        assert torch.equal(_bits(whole_replaced), _bits(each_replaced)), name
        changed = (whole_replaced != today).any(dim=1)
        assert bool(changed[readable & ~hides].all()), name
        if name == "p":
            assert torch.equal(_bits(whole_replaced[hides]), _bits(today[hides]))
        total, count = sums[f"variable:{name}"]
        assert torch.equal(total, torch.cat([sums[part][0].reshape(-1) for part in own]))
        assert torch.equal(count, torch.cat([sums[part][1].reshape(-1) for part in own]))
        with pytest.raises(ValueError, match=f"variable:{name}"):
            encoder(batch, tags, replaced={f"variable:{name}": value, f"offset_scale@{name}": torch.zeros(2)})


# ── on the card ───────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_the_encoder_trains_forward_and_backward_on_the_card(family):
    """On the card the encoder reads a batch as the processor does, within the card's rounding, everything float32
    there; and it trains: at the first step every weight takes a finite gradient, not 0 throughout, through forward
    and backward; steps of Adam bring a loss down; and the scaling's buffers stay as they were."""
    card = torch.device("cuda")
    designs = _drawn(family, 8, seed=18)
    recorded = _recorded(designs, seed=19)
    tags = tag_features(designs, family)
    scaling = fit_set_scaling(_batch(designs, recorded), _FLAGS)
    want, readable_want = _encoder(scaling)(_batch(designs, recorded), tags)
    encoder = _encoder(scaling, device=card)
    batch = _batch(designs, recorded, device=card)
    got, readable = encoder(batch, tags)
    assert (got.device.type, readable.device.type, got.dtype) == ("cuda", "cuda", torch.float32)
    assert torch.equal(readable.cpu(), readable_want) and bool(readable_want.all())
    # The card's convolutions round more coarsely than the processor's by default: about 1e-6 apart here.
    torch.testing.assert_close(got.cpu(), want.detach(), rtol=0.0, atol=1e-4)

    target = torch.randn(got.shape, generator=torch.Generator().manual_seed(28)).to(card)
    buffers = {name: value.clone() for name, value in encoder.named_buffers()}
    optimizer = torch.optim.Adam(encoder.parameters(), lr=1e-3)
    losses = []
    for step in range(40):
        optimizer.zero_grad()
        representation, _ = encoder(batch, tags)
        loss = (representation - target).pow(2).mean()
        loss.backward()
        if step == 0:
            for name, parameter in encoder.named_parameters():
                assert parameter.grad is not None and parameter.grad.dtype == torch.float32, name
                assert bool(torch.isfinite(parameter.grad).all()) and bool(parameter.grad.any()), name
        optimizer.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < 0.5 * losses[0], losses
    assert all(torch.equal(value, buffers[name]) for name, value in encoder.named_buffers())
