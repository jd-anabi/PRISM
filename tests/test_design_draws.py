"""The design draws (core/SBI/design_draws.py): each training row's experiment design drawn from an experiment's family,
the design of an experiment's own recordings, a design's tones and its tags, and the grid of lengths a design's
recordings take.

WHAT THESE LOCK DOWN, on the processor, for the typed 3D model's development family (its acceptance family with
recordings of 1 to 10 s) and families made from it:
    * Every draw holds at least one recording and keeps the family's caps, its slots filled from the first: its
      spontaneous recordings, then each condition's recordings together, a condition's components the same in each.
    * The counts follow the uniform law cut by the cap on the recordings in all, against the law enumerated exactly;
      the kinds follow their weights and the entry points are drawn uniformly; every setting lies in its box, a log box
      drawn log-uniformly and a linear one uniformly, a sign uniformly among a choice's; the lengths lie on the grid,
      drawn uniformly, each recording its own.
    * The same generator gives the same designs, a fixed set's (its generator salted from its seed) among them, and
      torch's own generator is left as it was.
    * A family with no spontaneous recording draws only driven ones, and one with no condition only spontaneous ones.
    * Each design keeps every variable kept at 1 and each kept below 1 at its chance, drawn after the lengths, so that a
      family whose every variable is kept at 1 draws the designs it drew before, bit for bit; an experiment's own
      design keeps every variable unless a subset is named; and the kept variables follow their rows wherever rows are
      cut, joined or repeated.
    * The design of an experiment holds its recordings, its own or those a caller names; a slot's components are its
      condition's, each a drive's component; its tones are its two lowest sines, two at one frequency by entry point.
    * A tag holds a component's kind, entry point, settings and sign, and is the component's own, whatever its place.
    * The grid of lengths: 16 whole numbers of frames, log-spaced from 1,000 to 10,000 on the development family's box,
      inside its box, each once; a fixed length is one.
    * What cannot be drawn, designed or tagged is a ValueError.

Nothing here writes a file or touches the card.
"""
import hashlib
import math
from dataclasses import fields, replace

import numpy as np
import pytest
import torch
from scipy import stats

from core import config, drives
from core.experiments import (SETTINGS, Box, Channel, Choice, ComponentSpec, Condition, Fixed, Recording,
                              read_experiment)
from core.SBI import design_draws
from core.SBI.design_draws import KINDS, Designs, designs_of, draw_designs, length_grid, tag_features
from core.SBI.training_rows import fixed_generator

_MODEL = "HairBundleGatingSpring3D"
_FRAME = 0.001
# The development family's grid of lengths, in frames of 1 ms: 1,000 frames times 10 to the i/15, i = 0 to 15, each
# rounded to the nearest whole frame.
_GRID = (1000, 1166, 1359, 1585, 1848, 2154, 2512, 2929, 3415, 3981, 4642, 5412, 6310, 7356, 8577, 10000)
# The least p a statistical test of a law may give, at its fixed seed.
_P = 1e-3
_TONE_BOXES = {"amp": Box(1e-13, 6e-12, "log"), "freq": Box(2.26, 226.0, "log"),
               "phase": Box(0.0, 2 * math.pi, "linear"), "offset": Fixed(0.0)}
_EVERY_KIND_BOXES = {
    "sin": _TONE_BOXES,
    "step": {"amp": Box(-3e-12, 3e-12, "linear"), "onset": Box(0.5, 1.0, "linear")},
    "triangular": {"amp": Box(1e-13, 6e-12, "log"), "freq": Box(2.26, 226.0, "log"), "phase": Fixed(1.0),
                   "offset": Box(-1e-12, 1e-12, "linear")},
    "exponential": {"amp": Box(1e-13, 1e-12, "log"), "onset": Box(0.0, 0.5, "linear"), "tau": Box(0.5, 5.0, "log"),
                    "sign": Choice((1, -1))},
}
_FIELDS = design_draws.DESIGN_FIELDS


@pytest.fixture(scope="module")
def development():
    """The hair bundle's development experiment."""
    return read_experiment(config.experiments_folder(_MODEL) / "development.json")


@pytest.fixture(scope="module")
def family(development):
    return development.family


def _every_kind(family, weights=(1.0, 2.0, 3.0, 4.0)):
    """``family`` drawing every kind, at ``weights`` in the order of ``KINDS``, on three entry points, each condition
    recorded once, so that a driven slot shows one draw of its condition's components."""
    return replace(family, kinds=dict(zip(KINDS, weights)), entry_points=("F", "G", "H"), boxes=_EVERY_KIND_BOXES,
                   repeats=(1, 1))


def _sine(entry: str, freq: float, amp: float = 2e-12, phase: float = 0.0) -> ComponentSpec:
    return ComponentSpec("sin", entry, {"amp": amp, "freq": freq, "phase": phase, "offset": 0.0})


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    """A tensor's bits, so that two NaN compare equal: a float's as the whole number of its width."""
    return tensor.view(torch.int64) if tensor.dtype == torch.float64 else tensor


def _same(one: Designs, other: Designs) -> bool:
    return (one.entry_points, one.variables) == (other.entry_points, other.variables) and all(
        getattr(one, name).shape == getattr(other, name).shape
        and torch.equal(_bits(getattr(one, name)), _bits(getattr(other, name))) for name in _FIELDS)


def _first_slots(designs: Designs) -> torch.Tensor:
    """Where each condition's recordings start: a driven slot whose condition is not its left neighbour's."""
    condition = designs.condition
    changed = torch.ones_like(condition, dtype=torch.bool)
    changed[:, 1:] = condition[:, 1:] != condition[:, :-1]
    return (condition >= 0) & changed


def _chi_square_p(observed, probabilities) -> float:
    """The p of a chi-square test of the counts ``observed`` (a value's count, by value) against ``probabilities`` (a
    value's chance, by value), the values whose expected count is below 5 merged into one. A value outside the law
    fails at once."""
    total = sum(observed.values())
    assert set(observed) <= set(probabilities), sorted(set(observed) - set(probabilities))
    keys = sorted(probabilities)
    expected = np.array([probabilities[key] * total for key in keys])
    counted = np.array([observed.get(key, 0) for key in keys], dtype=np.float64)
    small = expected < 5
    if small.any():
        expected = np.append(expected[~small], expected[small].sum())
        counted = np.append(counted[~small], counted[small].sum())
    return float(stats.chisquare(counted, expected).pvalue)


def _counted(values) -> dict:
    found, counts = np.unique(np.asarray(values), return_counts=True)
    return {int(value): int(count) for value, count in zip(found, counts)}


def _counted_triples(spontaneous, conditions, driven) -> dict:
    found, counts = np.unique(torch.stack([spontaneous, conditions, driven], 1).numpy(), axis=0, return_counts=True)
    return {tuple(int(v) for v in value): int(count) for value, count in zip(found, counts)}


def _sum_law(count: int, lo: int, hi: int) -> np.ndarray:
    """The law of the sum of ``count`` whole numbers each uniform from ``lo`` to ``hi``, by the sum."""
    one = np.zeros(hi + 1)
    one[lo:hi + 1] = 1.0 / (hi - lo + 1)
    law = np.array([1.0])
    for _ in range(count):
        law = np.convolve(law, one)
    return law


def _exact_count_laws(family):
    """The law of the counts, enumerated: each count uniform over its range, kept when the recordings in all lie within
    the family's range and number at least one. The law of (spontaneous recordings, conditions, driven recordings);
    and the law of one condition's recordings, among the rows that hold a condition, the same for the first condition
    as for the last, since the conditions' counts are drawn alike and only their sum is cut."""
    least, most = max(family.recordings[0], 1), family.recordings[1]
    repeats = range(family.repeats[0], family.repeats[1] + 1)
    joint, one = {}, {}
    for conditions in range(family.conditions[0], family.conditions[1] + 1):
        driven = _sum_law(conditions, *family.repeats)
        others = _sum_law(conditions - 1, *family.repeats) if conditions else None
        for spontaneous in range(family.spontaneous[0], family.spontaneous[1] + 1):
            for total, chance in enumerate(driven):
                if chance and least <= spontaneous + total <= most:
                    joint[spontaneous, conditions, total] = joint.get((spontaneous, conditions, total), 0.0) + chance
            if others is None:
                continue
            for mine in repeats:
                for rest, chance in enumerate(others):
                    if chance and least <= spontaneous + mine + rest <= most:
                        one[mine] = one.get(mine, 0.0) + chance
    return ({key: chance / sum(joint.values()) for key, chance in joint.items()},
            {key: chance / sum(one.values()) for key, chance in one.items()})


# ── the draw ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_every_draw_respects_the_caps_and_holds_a_recording(family):
    """10,000 designs of the development family, each a row of as many slots as its most recordings in all and as
    many components a slot as its most a condition, on the processor: each holds 1 to 32 recordings, its present slots
    the first; at most 8 spontaneous, first; at most 12 conditions, each recorded 1 to 6 times, its recordings
    together, the conditions in order; each condition's 1 or 2 components the same in each of its recordings, the
    present ones first, a sine on F inside its boxes; and each recording a length of the grid. An absent slot has no
    length, no condition and no component; an absent component has no kind, no entry point, and NaN settings and
    sign."""
    designs = draw_designs(family, 10_000, torch.Generator().manual_seed(1), _GRID)
    rows, slots, width = designs.kind.shape
    assert (rows, slots, width) == (10_000, 32, 2)
    assert designs.entry_points == ("F",)
    for name, dtype, shape in (("present", torch.bool, (rows, slots)), ("frames", torch.int64, (rows, slots)),
                               ("condition", torch.int64, (rows, slots)), ("kind", torch.int64, (rows, slots, width)),
                               ("entry", torch.int64, (rows, slots, width)),
                               ("settings", torch.float64, (rows, slots, width, 4)),
                               ("sign", torch.float64, (rows, slots, width)), ("kept", torch.bool, (rows, 1))):
        tensor = getattr(designs, name)
        assert (tensor.dtype, tuple(tensor.shape), tensor.device.type) == (dtype, shape, "cpu"), name
    present, condition = designs.present, designs.condition
    total = present.sum(1)
    assert int(total.min()) >= 1 and int(total.max()) <= 32
    assert torch.equal(present, torch.arange(slots) < total[:, None])
    spontaneous = (present & (condition == -1)).sum(1)
    assert int(spontaneous.max()) <= 8
    # spontaneous first, then the conditions in order, each condition's recordings together
    both = present[:, 1:] & present[:, :-1]
    assert set(condition[:, 0].tolist()) <= {-1, 0}
    assert set((condition[:, 1:] - condition[:, :-1])[both].tolist()) <= {0, 1}
    conditions = condition.max(1).values + 1
    assert int(conditions.max()) <= 12
    for place in range(12):
        repeats = (condition == place).sum(1)
        held = conditions > place
        assert int(repeats[held].min()) >= 1 and int(repeats[held].max()) <= 6, place
        assert not repeats[~held].any(), place
    # absent slots, spontaneous slots and absent components
    absent = ~present
    assert (designs.frames[absent] == 0).all() and (condition[absent] == -1).all()
    driven = present & (condition >= 0)
    there = designs.kind >= 0
    assert not there[~driven].any()
    counts = there.sum(2)
    assert int(counts[driven].min()) == 1 and int(counts[driven].max()) == 2
    assert torch.equal(there, torch.arange(width) < counts[..., None])
    assert (designs.entry[~there] == -1).all() and (designs.kind[~there] == -1).all()
    assert designs.settings[~there].isnan().all() and designs.sign[~there].isnan().all()
    # a condition's components are the same in each of its recordings
    same = driven[:, 1:] & (condition[:, 1:] == condition[:, :-1])
    for name in ("kind", "entry", "settings", "sign"):
        tensor = _bits(getattr(designs, name))
        assert torch.equal(tensor[:, 1:][same], tensor[:, :-1][same]), name
    # the components: sines on F inside their boxes, a sign of 1
    assert set(designs.kind[there].tolist()) == {KINDS.index("sin")} and set(designs.entry[there].tolist()) == {0}
    settings = designs.settings[there]
    for i, name in enumerate(SETTINGS["sin"]):
        box = family.boxes["sin"][name]
        if isinstance(box, Fixed):
            assert (settings[:, i] == box.value).all(), name
        else:
            assert (settings[:, i] >= box.lo).all() and (settings[:, i] <= box.hi).all(), name
    assert (designs.sign[there] == 1.0).all()
    assert set(designs.frames[present].unique().tolist()) <= set(_GRID)


def test_the_counts_follow_the_uniform_law_cut_by_the_total_cap(family):
    """Each count is drawn uniformly over its range, and all of them again together until the recordings in all lie
    within the family's range: against the law enumerated exactly, the spontaneous recordings, the conditions and the
    driven recordings, jointly; the first condition's recordings and the last's, each with one condition's law; and
    the components of each condition, uniform over their range, which the cap does not cut. 20,000 designs of the
    development family at a fixed seed, each test at a p above 1e-3."""
    designs = draw_designs(family, 20_000, torch.Generator().manual_seed(12), _GRID)
    joint, one = _exact_count_laws(family)
    present, condition = designs.present, designs.condition
    spontaneous = (present & (condition == -1)).sum(1)
    conditions = condition.max(1).values + 1
    driven = (condition >= 0).sum(1)
    observed = _counted_triples(spontaneous, conditions, driven)
    assert _chi_square_p(observed, joint) > _P
    held = conditions > 0
    first = (condition == 0).sum(1)[held]
    last = (condition == (conditions - 1)[:, None]).sum(1)[held]
    assert _chi_square_p(_counted(first.numpy()), one) > _P
    assert _chi_square_p(_counted(last.numpy()), one) > _P
    components = (designs.kind >= 0).sum(2)[_first_slots(designs)]
    lo, hi = family.components
    assert _chi_square_p(_counted(components.numpy()), {k: 1 / (hi - lo + 1) for k in range(lo, hi + 1)}) > _P


def test_kinds_follow_their_weights(family):
    """A component's kind is drawn by the family's weights, and its entry point uniformly among the family's: 20,000
    designs of a family drawing every kind, at weights 1, 2, 3 and 4, on three entry points, each test at a p above
    1e-3. A family that draws two kinds draws no other."""
    every = _every_kind(family)
    designs = draw_designs(every, 20_000, torch.Generator().manual_seed(3), (1000,))
    there = designs.kind >= 0
    kinds = designs.kind[there].numpy()
    weights = np.array([1.0, 2.0, 3.0, 4.0])
    assert _chi_square_p(_counted(kinds), dict(enumerate(weights / weights.sum()))) > _P
    entries = designs.entry[there].numpy()
    assert designs.entry_points == ("F", "G", "H")
    assert _chi_square_p(_counted(entries), {0: 1 / 3, 1: 1 / 3, 2: 1 / 3}) > _P
    two = replace(every, kinds={"step": 1.0, "exponential": 3.0})
    drawn = draw_designs(two, 2_000, torch.Generator().manual_seed(3), (1000,))
    kinds = drawn.kind[drawn.kind >= 0]
    assert set(kinds.tolist()) == {KINDS.index("step"), KINDS.index("exponential")}


def test_settings_lie_in_their_boxes_and_log_boxes_are_log_uniform(family):
    """Each setting is drawn from its box: inside it, uniformly on a linear box and log-uniformly on a log box (each by
    a Kolmogorov-Smirnov test of where it lies in its box, in the log for a log box, at a p above 1e-3), at its value
    on a fixed one; the settings past a kind's own are NaN. An exponential's sign is drawn uniformly among its
    choice's; every other kind's is 1. 20,000 designs of a family drawing every kind."""
    every = _every_kind(family)
    designs = draw_designs(every, 20_000, torch.Generator().manual_seed(4), (1000,))
    for k, kind in enumerate(KINDS):
        mine = designs.kind == k
        values = designs.settings[mine]
        names = SETTINGS[kind]
        assert values.shape[0] > 1_000, kind
        assert values[:, len(names):].isnan().all(), kind
        for i, name in enumerate(names):
            box, drawn = every.boxes[kind][name], values[:, i].numpy()
            if isinstance(box, Fixed):
                assert (drawn == box.value).all(), (kind, name)
                continue
            assert (drawn >= box.lo).all() and (drawn <= box.hi).all(), (kind, name)
            if box.scale == "log":
                where = (np.log(drawn) - math.log(box.lo)) / (math.log(box.hi) - math.log(box.lo))
            else:
                where = (drawn - box.lo) / (box.hi - box.lo)
            assert stats.kstest(where, "uniform").pvalue > _P, (kind, name)
        signs = designs.sign[mine].numpy()
        if kind == "exponential":
            assert _chi_square_p(_counted(signs), {1: 0.5, -1: 0.5}) > _P
        else:
            assert (signs == 1.0).all(), kind


def test_lengths_lie_on_the_grid_uniformly(family):
    """Each recording's length is drawn uniformly from the grid, each recording its own: every present slot's frames
    a length of the grid, the lengths' counts uniform at a p above 1e-3, and two recordings of one condition of one
    length about as often as the grid's one length in 16 says; an absent slot has none."""
    designs = draw_designs(family, 10_000, torch.Generator().manual_seed(5), _GRID)
    present = designs.present
    frames = designs.frames[present]
    assert (designs.frames[~present] == 0).all()
    places = torch.searchsorted(torch.tensor(_GRID), frames)
    assert torch.equal(torch.tensor(_GRID)[places], frames)
    assert _chi_square_p(_counted(places.numpy()), {i: 1 / 16 for i in range(16)}) > _P
    condition = designs.condition
    together = present[:, 1:] & (condition[:, 1:] == condition[:, :-1]) & (condition[:, 1:] >= 0)
    alike = (designs.frames[:, 1:] == designs.frames[:, :-1])[together].double().mean()
    assert 0.04 < float(alike) < 0.09, float(alike)


def test_the_same_generator_gives_the_same_designs(family):
    """The draw reads the generator it is given and no other: two generators seeded alike give the same designs, bit
    for bit, a fixed set's generator (salted from its seed) among them; another seed, or the fixed set's salt, gives
    other designs; and torch's own generator is left as it was."""
    held = torch.get_rng_state()
    one, two = (draw_designs(family, 500, torch.Generator().manual_seed(7), _GRID) for _ in range(2))
    fixed_one, fixed_two = (draw_designs(family, 500, fixed_generator(7), _GRID) for _ in range(2))
    other = draw_designs(family, 500, torch.Generator().manual_seed(8), _GRID)
    assert _same(one, two) and _same(fixed_one, fixed_two)
    assert not _same(one, other) and not _same(one, fixed_one)
    assert torch.equal(torch.get_rng_state(), held)


def test_a_family_with_no_spontaneous_recording_draws_only_driven_ones(family):
    """With no spontaneous recording in its range, every recording of every design is driven, and holds a tone."""
    designs = draw_designs(replace(family, spontaneous=(0, 0)), 2_000, torch.Generator().manual_seed(6), _GRID)
    present = designs.present
    assert int(present.sum(1).min()) >= 1
    assert (designs.condition[present] >= 0).all()
    assert ((designs.kind >= 0).sum(2)[present] >= 1).all()
    assert torch.isfinite(designs.tones()[..., 0, 0][present]).all()


def test_a_family_with_no_condition_draws_only_spontaneous_ones(family):
    """With no condition in its range, and no kind, entry point or box, as the default experiment's family has, every
    recording is spontaneous: 1 to 8 a design, none with a component or a tone, and every tag 0."""
    spontaneous = replace(family, conditions=(0, 0), kinds={}, entry_points=(), boxes={})
    designs = draw_designs(spontaneous, 2_000, torch.Generator().manual_seed(6), _GRID)
    total = designs.present.sum(1)
    assert int(total.min()) >= 1 and int(total.max()) <= 8
    assert (designs.condition == -1).all() and (designs.kind == -1).all() and (designs.entry == -1).all()
    assert designs.settings.isnan().all() and designs.sign.isnan().all()
    assert designs.tones().isnan().all()
    tags = tag_features(designs, spontaneous)
    assert tags.shape == (2_000, 32, 2, 5) and not tags.any()


# ── the variables each design keeps ──────────────────────────────────────────────────────────────────────────────────

# The seven fields a design held before it held its kept variables; and the digests of the development family's 256
# designs drawn by a generator seeded 1 at its grid, of those seven fields and of the generator's state after the draw,
# each computed on the processor before the kept variables were drawn.
_HELD_BEFORE = ("present", "frames", "condition", "kind", "entry", "settings", "sign")
_DRAWN_BEFORE = "18c290cbeb560959be39276acb17f25ede407d6eba88e5e653298e37a3b32809"
_LEFT_BEFORE = "3a9dabd60bf66de5267f413024f1bf27f6ee5e2a9ae741f965d76b0ec8f2b005"


def _digest(tensors) -> str:
    """The sha256 of ``tensors``, each its type, its shape and its bytes, in order."""
    h = hashlib.sha256()
    for tensor in tensors:
        h.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        h.update(tensor.contiguous().numpy().tobytes())
    return h.hexdigest()


def _kept_as(family, keep: dict):
    """``family`` keeping each variable of ``keep``, in its order, at its chance."""
    return replace(family, keep=dict(keep))


def _of_two(development):
    """The development experiment with the open probability ``p`` recorded beside the position, kept half the time."""
    return replace(development, channels=development.channels + (Channel("p", "p", None, 0.0, 0.05),),
                   family=_kept_as(development.family, {"x": 1.0, "p": 0.5}))


def test_a_family_that_keeps_every_variable_draws_the_designs_it_drew_before_bit_for_bit(family):
    """A family whose every variable is kept at 1, the development family, draws the designs it drew before a design
    held its kept variables, bit for bit, and reads its generator no further: its 256 designs drawn by a generator
    seeded 1 at its grid, their seven fields and the generator's state after the draw, each the digest computed on the
    processor before the kept variables were drawn; and every row keeps its one variable, the position."""
    generator = torch.Generator().manual_seed(1)
    designs = draw_designs(family, 256, generator, _GRID)
    assert _digest([getattr(designs, name) for name in _HELD_BEFORE]) == _DRAWN_BEFORE
    assert _digest([generator.get_state()]) == _LEFT_BEFORE
    assert designs.variables == ("x",)
    kept = designs.kept
    assert (kept.dtype, tuple(kept.shape), kept.device.type) == (torch.bool, (256, 1), "cpu") and bool(kept.all())


def test_a_variable_kept_below_one_is_drawn_after_the_lengths_and_moves_nothing_drawn_before_it(family):
    """A variable kept below 1 is drawn last: the development family, and the same family keeping the open probability
    half the time, drawn by generators seeded alike, give the same designs in every field but the kept variables; the
    open probability is kept where the generator's next uniform number after the lengths, one a row, is under 0.5; and
    the two generators are left at the same state. Of three variables, the one kept at 1 between two kept below it reads
    nothing: those two are drawn together, a number a row each, in their order."""
    one_generator, two_generator = torch.Generator().manual_seed(2), torch.Generator().manual_seed(2)
    one = draw_designs(family, 2_000, one_generator, _GRID)
    two = draw_designs(_kept_as(family, {"x": 1.0, "p": 0.5}), 2_000, two_generator, _GRID)
    assert (one.variables, two.variables) == (("x",), ("x", "p"))
    for name in design_draws.DESIGN_FIELDS:
        if name != "kept":
            assert torch.equal(_bits(getattr(one, name)), _bits(getattr(two, name))), name
    after = torch.rand((2_000, 1), generator=one_generator, dtype=torch.float64)
    assert torch.equal(two.kept, torch.cat([torch.ones((2_000, 1), dtype=torch.bool), after < 0.5], dim=1))
    assert torch.equal(one_generator.get_state(), two_generator.get_state())
    plain, three_generator = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    draw_designs(family, 500, plain, _GRID)
    three = draw_designs(_kept_as(family, {"p": 0.5, "x": 1.0, "q": 0.25}), 500, three_generator, _GRID)
    after = torch.rand((500, 2), generator=plain, dtype=torch.float64)
    assert three.variables == ("p", "x", "q")
    assert torch.equal(three.kept, torch.stack([after[:, 0] < 0.5, torch.ones(500, dtype=torch.bool),
                                                after[:, 1] < 0.25], dim=1))
    assert torch.equal(plain.get_state(), three_generator.get_state())


def test_each_variable_is_kept_at_its_chance_and_one_kept_at_1_always_is(family):
    """Over 100,000 designs, the position, kept at 1, is kept in every one; the open probability, kept at 0.5, and a
    third variable kept at 0.2 are each kept in their share of the designs, and both together in the product of their
    shares, as drawn independently, each within four standard errors. A family of one or two spontaneous recordings,
    whose draw is quick."""
    few = replace(family, spontaneous=(1, 2), conditions=(0, 0), recordings=(1, 2), kinds={}, entry_points=(),
                  boxes={}, keep={"x": 1.0, "p": 0.5, "q": 0.2})
    rows = 100_000
    kept = draw_designs(few, rows, torch.Generator().manual_seed(11), _GRID).kept
    assert tuple(kept.shape) == (rows, 3) and bool(kept[:, 0].all())
    for name, held, chance in (("p", kept[:, 1], 0.5), ("q", kept[:, 2], 0.2), ("both", kept[:, 1] & kept[:, 2], 0.1)):
        share = float(held.double().mean())
        assert abs(share - chance) < 4 * math.sqrt(chance * (1 - chance) / rows), (name, share)


def test_a_design_of_the_experiment_keeps_every_variable_unless_a_subset_is_named(development):
    """An experiment's own design keeps every variable of the experiment, whatever its family's chances, unless a subset
    is named, which it keeps alone, whatever the order it is named in; its variables are the experiment's, in order,
    and the rest of the design is the same whichever are kept. A name that is no variable's is refused."""
    two = _of_two(development)
    whole = designs_of(two)
    assert whole.variables == ("x", "p") and whole.kept.tolist() == [[True, True]]
    alone = designs_of(development)
    assert alone.variables == ("x",) and alone.kept.tolist() == [[True]]
    for named, want in ((["p"], [[False, True]]), (("p", "x"), [[True, True]]), (["x"], [[True, False]])):
        some = designs_of(two, variables=named)
        assert some.kept.tolist() == want and some.variables == ("x", "p"), named
        assert all(torch.equal(_bits(getattr(some, name)), _bits(getattr(whole, name))) for name in _HELD_BEFORE)
    named = designs_of(two, [(None, 1_500), ("tone", 2_000)], variables=["p"])
    assert named.frames.tolist() == [[1_500, 2_000]] and named.kept.tolist() == [[False, True]]
    with pytest.raises(ValueError, match="'q'"):
        designs_of(two, variables=["q"])


def test_the_mask_follows_its_rows_through_taking_and_joining(development, family):
    """The kept variables are a field of the designs as the rest are (``DESIGN_FIELDS``, every tensor field in order),
    and follow their rows wherever rows are cut, joined or repeated: a training's rows taken and joined again, a
    check's designs taken a chunk at a time, and one design repeated for every row."""
    from core.SBI import set_calibration, set_training
    designs = draw_designs(_kept_as(family, {"x": 1.0, "p": 0.5}), 40, torch.Generator().manual_seed(4), _GRID)
    assert design_draws.DESIGN_FIELDS == _HELD_BEFORE + ("kept",)
    assert design_draws.DESIGN_FIELDS == tuple(field.name for field in fields(Designs)
                                               if isinstance(getattr(designs, field.name), torch.Tensor))
    assert bool(designs.kept[:, 1].any()) and not bool(designs.kept[:, 1].all())
    rows = set_training.Rows(theta=torch.arange(40.0)[:, None], nd=torch.zeros((40, 1)), rescale=torch.zeros((40, 1)),
                             designs=designs)
    taken = rows.taken(10, 25)
    assert torch.equal(taken.designs.kept, designs.kept[10:25]) and taken.designs.variables == ("x", "p")
    joined = set_training.Rows.joined([rows.taken(0, 10), taken, rows.taken(25, 40)])
    assert _same(joined.designs, designs) and torch.equal(joined.theta, rows.theta)
    assert _same(set_calibration._taken(designs, 10, 15), taken.designs)
    one = designs_of(_of_two(development), variables=["p"])
    repeated = set_training._repeated(one, 5)
    assert repeated.kept.tolist() == [[False, True]] * 5 and repeated.variables == ("x", "p")


# ── an experiment's design, its components and its tones ────────────────────────────────────────────────────────────

def test_designs_of_an_experiment_holds_its_recordings(development):
    """The design of an experiment is a row of its recordings, in its order, each at its own length: the development
    experiment's two spontaneous recordings and two at its tone, of 10,000 frames each, the tone's components those of
    its condition (``drives.condition_components``, in physical units), its one tone at 31.64 Hz on F; and the
    recordings a caller names instead, each a condition and a length in frames, in the caller's order."""
    designs = designs_of(development)
    assert designs.entry_points == ("F",)
    assert designs.present.tolist() == [[True] * 4] and designs.frames.tolist() == [[10_000] * 4]
    assert designs.condition.tolist() == [[-1, -1, 0, 0]]
    assert designs.kind.tolist() == [[[-1, -1], [-1, -1], [0, -1], [0, -1]]]
    assert designs.entry.tolist() == [[[-1, -1], [-1, -1], [0, -1], [0, -1]]]
    tone = torch.tensor([2e-12, 31.64, 0.0, 0.0], dtype=torch.float64)
    for slot in (2, 3):
        assert torch.equal(designs.settings[0, slot, 0], tone) and designs.sign[0, slot, 0] == 1.0
        assert designs.settings[0, slot, 1].isnan().all() and designs.sign[0, slot, 1].isnan()
    assert designs.settings[0, :2].isnan().all() and designs.sign[0, :2].isnan().all()
    assert designs.components(0, 2) == designs.components(0, 3) == drives.condition_components(
        development.conditions[0])
    assert designs.components(0, 0) == designs.components(0, 1) == []
    tones = designs.tones()
    assert tones.shape == (1, 4, 2, 2) and tones.dtype == torch.float64
    assert tones[0, 2, 0].tolist() == [31.64, 0.0] and tones[0, 3, 0].tolist() == [31.64, 0.0]
    assert tones[0, 2:, 1].isnan().all() and tones[0, :2].isnan().all()
    named = designs_of(development, [("tone", 2_000), (None, 1_234), ("tone", 10_000)])
    assert named.frames.tolist() == [[2_000, 1_234, 10_000]] and named.condition.tolist() == [[0, -1, 0]]
    assert named.components(0, 0) == named.components(0, 2) == designs.components(0, 2)
    assert named.components(0, 1) == []


def test_a_slot_s_components_are_its_drives_components(family):
    """A drawn slot's components, read off its tensors, are a drive's components: as many as its condition has, each on
    an entry point the family names, of its kind, with exactly its kind's settings, each a float inside its box, and
    its sign, each building its carrier (``drives.carrier``); none for a spontaneous recording. A slot that holds no
    recording has none to give."""
    every = _every_kind(family)
    designs = draw_designs(every, 300, torch.Generator().manual_seed(9), (1000,))
    times = torch.linspace(0.0, 1.0, 5, dtype=torch.float64)
    seen = set()
    for row, slot in designs.present.nonzero().tolist():
        made = designs.components(row, slot)
        assert len(made) == int((designs.kind[row, slot] >= 0).sum()), (row, slot)
        for component in made:
            assert component.entry in every.entry_points and component.kind in KINDS
            assert list(component.settings) == list(SETTINGS[component.kind])
            for name, value in component.settings.items():
                box = every.boxes[component.kind][name]
                assert type(value) is float
                assert value == box.value if isinstance(box, Fixed) else box.lo <= value <= box.hi
            assert component.sign in ((1.0, -1.0) if component.kind == "exponential" else (1.0,))
            assert drives.carrier(component.kind, component.settings, times, component.sign).shape == (1, 5)
            seen.add(component.kind)
    assert seen == set(KINDS)
    row, slot = (~designs.present).nonzero()[0].tolist()
    with pytest.raises(ValueError, match="holds no recording"):
        designs.components(row, slot)


def test_the_tones_are_the_two_lowest_sines_ties_by_entry_point(development):
    """A recording's tones are its sines, the two lowest in frequency, in hertz, each with the place of its entry point
    among the family's: two at one frequency in order of entry point, the lower first; a component of another kind is
    no tone, and a sine past the two lowest is told by its tag alone; a recording with one sine has one tone, and one
    with none, or a spontaneous one, none (NaN)."""
    step = ComponentSpec("step", "F", {"amp": 1e-12, "onset": 0.5})
    triangle = ComponentSpec("triangular", "F", {"amp": 1e-12, "freq": 5.0, "phase": 0.0, "offset": 0.0})
    family = replace(development.family, components=(1, 5), entry_points=("F", "G"))
    experiment = replace(development, family=family, conditions=(
        Condition("many", (_sine("F", 50.0), step, _sine("G", 10.0), triangle, _sine("F", 10.0))),
        Condition("one", (_sine("G", 20.0),)),
        Condition("none", (step,))),
        recordings=(Recording(None, 10.0), Recording("many", 10.0), Recording("one", 10.0), Recording("none", 10.0)))
    tones = designs_of(experiment).tones()
    nan = [math.nan, math.nan]
    want = torch.tensor([[nan, nan], [[10.0, 0.0], [10.0, 1.0]], [[20.0, 1.0], nan], [nan, nan]], dtype=torch.float64)
    torch.testing.assert_close(tones, want[None], rtol=0.0, atol=0.0, equal_nan=True)


# ── the tags ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_tag_holds_the_kind_the_entry_point_the_settings_and_the_sign(development):
    """A component's tag: its kind one-hot over the family's kinds, its entry point one-hot over the family's, each of
    its settings placed in [0, 1] by its box (a log box in the log, a fixed setting at 0.5, a setting past its kind's
    0) and its sign; an absent component's tag, and a spontaneous recording's, all 0, in single precision."""
    every = _every_kind(development.family)
    sine = _sine("G", 226.0, amp=math.sqrt(1e-13 * 6e-12), phase=math.pi)
    exponential = ComponentSpec("exponential", "H", {"amp": 1e-13, "onset": 0.25, "tau": 5.0}, -1)
    step = ComponentSpec("step", "F", {"amp": 0.0, "onset": 1.0})
    experiment = replace(development, family=every, conditions=(
        Condition("mixed", (sine, exponential)), Condition("stepped", (step,))),
        recordings=(Recording(None, 10.0), Recording("mixed", 10.0), Recording("stepped", 10.0)))
    tags = tag_features(designs_of(experiment), every)
    assert tags.dtype == torch.float32 and tags.shape == (1, 3, 2, 4 + 3 + 4 + 1)
    want = torch.zeros((1, 3, 2, 12))
    want[0, 1, 0] = torch.tensor([1, 0, 0, 0, 0, 1, 0, 0.5, 1.0, 0.5, 0.5, 1.0])
    want[0, 1, 1] = torch.tensor([0, 0, 0, 1, 0, 0, 1, 0.0, 0.5, 1.0, 0.0, -1.0])
    want[0, 2, 0] = torch.tensor([0, 1, 0, 0, 1, 0, 0, 0.5, 1.0, 0.0, 0.0, 1.0])
    torch.testing.assert_close(tags, want, rtol=0.0, atol=1e-6)


def test_the_tags_ignore_the_order_of_components(development, family):
    """A component's tag is its own, whatever its place among its condition's: a condition of two sines given in either
    order has the same tags, turned around, and the same sum over its components; and so has every drawn design whose
    components are turned around."""
    low, high = _sine("F", 10.0, amp=1e-12, phase=1.0), _sine("F", 100.0, amp=3e-12, phase=2.0)
    tags_one, tags_two = (tag_features(designs_of(replace(development, conditions=(Condition("tone", pair),))),
                                       family) for pair in ((low, high), (high, low)))
    assert tags_one[0, 2:].any()
    assert torch.equal(tags_one, tags_two.flip(2)) and torch.equal(tags_one.sum(2), tags_two.sum(2))
    designs = draw_designs(family, 1_000, torch.Generator().manual_seed(10), _GRID)
    turned = replace(designs, **{name: getattr(designs, name).flip(2) for name in ("kind", "entry", "settings",
                                                                                   "sign")})
    tags, tags_turned = tag_features(designs, family), tag_features(turned, family)
    assert tags.any()
    assert torch.equal(tags_turned, tags.flip(2)) and torch.equal(tags_turned.sum(2), tags.sum(2))


# ── the grid of lengths ──────────────────────────────────────────────────────────────────────────────────────────────

def test_the_length_grid_has_16_whole_frame_lengths_from_1000_to_10000(family):
    """The development family's box of lengths, 1 to 10 s on a log scale, at frames of 1 ms: 16 lengths, 1,000 frames
    times 10 to the i/15, each rounded to the nearest whole frame, ascending, each a whole number."""
    assert design_draws.LENGTH_GRID_SIZE == 16
    assert family.length == Box(1.0, 10.0, "log")
    grid = length_grid(family.length, _FRAME)
    assert grid == _GRID == tuple(round(1000 * 10 ** (i / 15)) for i in range(16))
    assert all(type(frames) is int for frames in grid)


def test_the_length_grid_lies_inside_its_box_on_whole_frames():
    """A linear box is spread evenly; a box's end that is not a whole number of frames gives the nearest whole number
    inside the box; rounding's duplicates are removed; a fixed length is a grid of one; and a log box of 1 to 60 s runs
    from 1,000 to 60,000 frames."""
    assert length_grid(Box(1.0, 2.0, "linear"), _FRAME, 5) == (1000, 1250, 1500, 1750, 2000)
    assert length_grid(Box(1.0005, 1.9995, "linear"), _FRAME, 3) == (1001, 1500, 1999)
    assert length_grid(Box(1.0, 1.003, "linear"), _FRAME) == (1000, 1001, 1002, 1003)
    assert length_grid(Fixed(10.0), _FRAME) == (10_000,)
    sixty = length_grid(Box(1.0, 60.0, "log"), _FRAME)
    assert (len(sixty), sixty[0], sixty[-1]) == (16, 1000, 60_000)


# ── what cannot be drawn, designed or tagged ─────────────────────────────────────────────────────────────────────────

def test_what_cannot_be_drawn_designed_or_tagged_is_a_value_error(development, family):
    """A caller's mistake, each a ValueError saying what was wrong: a count of rows that is not a whole number from 1; a
    generator that is not a processor's torch generator (with none, torch's own would be read, and the same generator
    would no longer give the same designs); a grid that is not whole numbers of frames, at least two, ascending; a
    family none of whose designs holds a recording within its range of recordings in all; a grid of lengths at a frame
    interval that is not above 0, of a size below 2, of a fixed length that is not a whole number of frames, or of a box
    that holds no whole number of frames, at least two; an experiment's design of no recording, of a condition it does
    not hold or of a length below two frames; and a tag of a component its family could not draw, of a kind it does not
    draw, on an entry point it does not name, or with a setting outside its box."""
    generator = torch.Generator().manual_seed(0)
    cases = [
        (lambda: draw_designs(family, -1, generator, _GRID), "rows"),
        (lambda: draw_designs(family, True, generator, _GRID), "rows"),
        (lambda: draw_designs(family, 2.0, generator, _GRID), "rows"),
        (lambda: draw_designs(family, 0, generator, _GRID), "rows"),
        (lambda: draw_designs(family, 10, None, _GRID), "generator"),
        (lambda: draw_designs(family, 10, 7, _GRID), "generator"),
        (lambda: draw_designs(family, 10, generator, ()), "grid"),
        (lambda: draw_designs(family, 10, generator, (2000, 1000)), "grid"),
        (lambda: draw_designs(family, 10, generator, (1, 1000)), "grid"),
        (lambda: draw_designs(replace(family, spontaneous=(0, 0), conditions=(0, 0)), 10, generator, _GRID),
         "no design"),
        (lambda: draw_designs(replace(family, spontaneous=(0, 0), repeats=(5, 5), recordings=(1, 4)), 10, generator,
                              _GRID), "no design"),
        (lambda: length_grid(family.length, 0.0), "frame interval"),
        (lambda: length_grid(family.length, _FRAME, 1), "size"),
        (lambda: length_grid(Fixed(10.0005), _FRAME), "whole number of frames"),
        (lambda: length_grid(Box(0.0001, 0.0015, "linear"), _FRAME), "whole number of frames"),
        (lambda: designs_of(development, []), "no recording"),
        (lambda: designs_of(development, [("drift", 1_000)]), "drift"),
        (lambda: designs_of(development, [(None, 1)]), "frames"),
        (lambda: tag_features(designs_of(replace(development, conditions=(
            Condition("tone", (ComponentSpec("step", "F", {"amp": 1e-12, "onset": 0.5}),)),))), family), "step"),
        (lambda: tag_features(designs_of(replace(development, family=replace(family, entry_points=("F", "G")),
                                                 conditions=(Condition("tone", (_sine("G", 31.64),)),))), family),
         "'G'"),
        (lambda: tag_features(designs_of(replace(development, conditions=(Condition("tone", (_sine("F", 500.0),)),))),
                              family), "freq"),
    ]
    for call, words in cases:
        with pytest.raises(ValueError, match=words):
            call()
