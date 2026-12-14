"""The one seeding context the set path's seeded stages and ``sets smoke`` run inside (``seeded``), and the one rule
for a seed a run is handed (``require_seed``).

Here, at the top of ``core``, so that a caller that only seeds a run imports nothing more: this module imports only
``contextlib`` and the stdlib-only ``core.refusals``; torch and numpy are imported when the context is entered.

It restores what it borrowed, so an in-process ``main(argv)`` never changes the calling process's
streams -- the tool's tests run in-process, and a leaked seed makes one test's numbers depend on
which tests ran before it.

Seeded runs are NOT bitwise-reproducible on CUDA or across devices: a kernel's reduction order is not
fixed. The seed buys a repeatable EXPERIMENT on one device, not a repeatable number.
"""
import contextlib

from core.refusals import describe, refuse, require_at_least

#: The largest seed ``seeded`` can take: ``torch.manual_seed``'s documented ceiling,
#: 0xffff_ffff_ffff_ffff. One above it raises "Overflow when unpacking long long", a bare ValueError,
#: from inside the block -- that is, after a run has opened its record.
SEED_MAX = 2 ** 64 - 1

def require_seed(seed) -> int:
    """The one rule for a seed a run is handed: a whole number from 0 to ``SEED_MAX``, refused under
    the field key ``seed`` before anything is spent. Every seeded stage of the set path applies it, so
    none can disagree with another; ``--seed`` is ``type=int`` and takes any integer.

    The floor is ``require_at_least``'s, sentence and all: 0 is ``SeedSequence``'s floor, and the
    sweep derives every per-point stream through one. The ceiling is its own sentence through
    ``refuse`` rather than ``require_between``, the one rule with an upper end, because that rule
    compares and prints in float: it renders both ends of this range as "1.84467e+19" ("must be
    between 0 and 1.84467e+19; got 1.84467e+19"), and ``float(2**64 - 1)`` rounds up to 2**64, so it
    would refuse ``SEED_MAX`` itself.
    """
    seed = require_at_least("seed", seed, 0)
    if seed > SEED_MAX:
        what = describe("seed")
        refuse("seed", f"{what[0].upper()}{what[1:]} must be at most {SEED_MAX}, the largest the "
                    f"random number generator accepts; got {seed}.")
    return seed


@contextlib.contextmanager
def seeded(seed: int, device):
    """Run the block with torch and numpy seeded from ``seed``, restoring both afterwards.

    :param seed: the seed. numpy takes ``seed % 2**32``, which is its whole accepted range.
    :param device: the ``torch.device`` the block draws on. A CUDA device is forked as well as the
                   CPU, and ``torch.manual_seed`` seeds the CPU and every CUDA device, so the fork is
                   what makes the restore complete. A CPU device forks no CUDA generator --
                   ``fork_rng(devices=[cpu])`` raises -- so it seeds the CPU generator ALONE: under
                   ``torch.manual_seed`` a CPU run left each card's generator
                   pinned at its seed after the block, and two runs at one seed made the next CUDA
                   draws identical.
    """
    import numpy as np
    import torch
    devices = [device] if getattr(device, "type", None) == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        state = np.random.get_state()
        try:
            if devices:
                torch.manual_seed(int(seed))
            else:
                torch.default_generator.manual_seed(int(seed))
            np.random.seed(int(seed) % 2**32)
            yield
        finally:
            np.random.set_state(state)
