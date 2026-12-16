"""The keys of a training's passes, and the generator a fixed set draws from.

A training on sets of recordings (core/SBI/set_training.py), the calibration of a set posterior
(core/SBI/set_calibration.py) and its readable predictive check (core/SBI/set_predictive.py) draw each call's dynamics
key and measurement-noise key from a torch generator of their own, seeded by their seed (``pass_keys``), so that their
calls differ, a run of the same seed repeats them, and torch's own generators are never drawn from. A fixed set, such
as a training's validation rows, draws from a generator of its own seeded from its seed through a salt
(``fixed_generator``), which is never the generator a training seeded alike draws from, so that a fixed set and a
training may share a seed. Nothing here simulates or writes anything.
"""
from __future__ import annotations

import numbers

import torch

from core.Solvers import fused

# A fixed set's generator is seeded from its seed through a salt, an odd multiplier and an odd constant modulo 2**63
# (``fixed_generator``), so that it is never the generator a training seeded alike draws its passes' keys from.
_SALT_MULTIPLIER = 0x9E3779B97F4A7C15
_SALT_ADDED = 0x632BE59BD9B4E019
# The seeds torch's generators take, from -2**63 to 2**64 - 1; a negative one is read as itself modulo 2**64.
_SEEDS = range(-2 ** 63, 2 ** 64)


def pass_keys(generator: torch.Generator) -> tuple[fused.Key, fused.Key]:
    """A pass's dynamics key and measurement-noise key: four 32-bit words drawn from ``generator``, the training's own,
    seeded by its seed, so that its passes differ and the training repeats itself; torch's own generators are left as
    they were. A fixed set draws its keys from a generator of its own (``fixed_generator``), never the one a training
    seeded alike draws from."""
    words = torch.randint(0, 2 ** 32, (4,), generator=generator, dtype=torch.int64, device=generator.device).tolist()
    return (words[0], words[1]), (words[2], words[3])


def fixed_generator(seed: int) -> torch.Generator:
    """The processor generator a fixed set of seed ``seed`` draws its keys from, seeded from ``seed`` through a salt:
    the seed, read as torch reads a seed (modulo 2**64), times an odd multiplier plus an odd constant, modulo 2**63.
    That salted seed less the seed is odd, so the two differ in their lowest 32 bits, the bits torch's processor
    generator is seeded from: the fixed set's generator is never ``torch.Generator().manual_seed(seed)``, which a
    training of the same seed draws its passes' keys from, and a fixed set and a training may share a seed. The same
    seed gives the same generator; and seeds that differ only above their lowest 32 bits are one seed to torch's
    processor generator, so they give one fixed set, as they give one training. A ValueError for a seed torch's
    generators do not take: a whole number past either end of their range, a bool, or a float (2.0 among them) or
    anything else that is not a whole number."""
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or int(seed) not in _SEEDS:
        raise ValueError(f"A fixed set's seed is a whole number from -2**63 to 2**64 - 1, as torch's generators take "
                         f"it; got {seed!r}.")
    seed = int(seed)
    salted = (_SALT_MULTIPLIER * (seed % 2 ** 64) + _SALT_ADDED) % 2 ** 63
    return torch.Generator().manual_seed(salted)
