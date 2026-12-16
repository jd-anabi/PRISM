"""The keys of a training's passes and the generator a fixed set draws from (core/SBI/training_rows.py).

WHAT THESE LOCK DOWN, on the processor:
    * A training's keys, drawn from a generator of its own seeded by its seed, repeat at that seed and differ at
      another; each call's dynamics key is not its noise key; and drawing them leaves torch's own generator as it was.
    * A fixed set's keys at a seed, drawn from a generator of its own salted from the seed, are not a training's first
      pass's at that seed, and are the same at every making.
    * A fixed set's seed is a whole number torch's generators take; seeds that differ only above their lowest 32 bits
      are one seed, for a fixed set as for a training.

Nothing here simulates anything or writes a file.
"""
import numpy as np
import pytest
import torch

from core.SBI import training_rows


def _keys(generator: torch.Generator, calls: int = 3) -> list:
    """The keys of ``calls`` calls drawn from ``generator`` in turn, as a training draws one pair a call."""
    return [training_rows.pass_keys(generator) for _call in range(calls)]


def test_a_trainings_keys_repeat_at_its_seed_and_differ_at_another():
    """A training draws each call's dynamics key and measurement-noise key from a generator of its own, seeded by its
    seed: its calls' keys differ from one another, the dynamics key from the noise key, a training of the same seed
    draws the same keys, another seed draws others, and torch's own processor generator is drawn from by none of
    them."""
    held = torch.get_rng_state()
    first = _keys(torch.Generator().manual_seed(11))
    assert torch.equal(torch.get_rng_state(), held), "a training drew from torch's processor generator"
    assert all(key != noise_key for key, noise_key in first)
    assert len({pair for pair in first}) == len(first)
    assert all(len(key) == 2 and all(0 <= word < 2 ** 32 for word in key) for pair in first for key in pair)
    assert _keys(torch.Generator().manual_seed(11)) == first
    assert not set(_keys(torch.Generator().manual_seed(12))) & set(first)


def test_the_fixed_set_keys_differ_from_a_trainings_pass_keys_at_the_same_seed():
    """A fixed set's keys at a seed are drawn from a generator of its own (``fixed_generator``), salted from the seed,
    so that a fixed set and a training may share a seed: the set's keys are not the first pass's keys of a training
    whose own generator is seeded alike. They are the same at every making, and drawing them leaves torch's own
    generator as it was."""
    held = torch.get_rng_state()
    for seed in (0, 1, 7, 2 ** 31 - 1):
        keys = training_rows.pass_keys(training_rows.fixed_generator(seed))
        assert keys != training_rows.pass_keys(torch.Generator().manual_seed(seed)), seed
        assert keys == training_rows.pass_keys(training_rows.fixed_generator(seed))
        assert keys[0] != keys[1], seed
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

    def fixed(seed):
        return training_rows.pass_keys(training_rows.fixed_generator(seed))

    assert fixed(np.int64(5)) == fixed(5)
    assert fixed(5) == fixed(5 + 2 ** 32) != fixed(6)
    assert (training_rows.pass_keys(torch.Generator().manual_seed(5))
            == training_rows.pass_keys(torch.Generator().manual_seed(5 + 2 ** 32)))
