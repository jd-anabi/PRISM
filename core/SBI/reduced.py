"""What the network reads of each recording: a ``Reduced``, a pass's recordings simulated and reduced on the card by the
trainer's simulation call (core/SBI/training_rows.py), or recordings a caller already held reduced by the same code, and
read by the network and its in-distribution check (core/SBI/hybrid.py) and by the set records' element spread
(core/SBI/set_records.py).

A module of its own, which imports nothing of PRISM, so that the network reads it without importing the
trainer's simulation call, through which the drives of an experiment are reached. Nothing here writes a file. Both
front ends reach this module through the set records: the command line's ``sets`` family (core/tool/sets.py), and
the window's steps on sets of recordings.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class Reduced:
    """What the trainer reads of each recording, on the processor, in the caller's row order: ``traces`` (rows, frames)
    float32 (in pinned memory, as a pass leaves them), each recording less its mean over its population standard
    deviation (0 throughout where that deviation is not above 0); ``offset`` (rows,), its mean, in the channel's units;
    ``log_scale`` (rows,), the log of its standard deviation (minus infinity for a constant recording); ``statistics``
    (rows, width), the chosen sets' numbers, in the order chosen; ``finite`` (rows,) bool, whether every frame of the
    recording, its offset, its log scale and every number are finite; and ``final`` (rows, variables), the state at its
    last frame, empty, (rows, 0), for recordings reduced by ``training_rows.reduce_recordings``. The offset, the log
    scale, the numbers and the final states are float32."""
    traces: torch.Tensor
    offset: torch.Tensor
    log_scale: torch.Tensor
    statistics: torch.Tensor
    finite: torch.Tensor
    final: torch.Tensor
