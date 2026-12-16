"""What the in-distribution check reads of each recording: a ``Reduced``, the rows the set records' element spread
lays a batch's recordings out in (core/SBI/set_records.py), read by the check (core/SBI/hybrid.py).

A module of its own, which imports nothing of PRISM, so that the check reads it without importing the simulation,
through which the drives of an experiment are reached. Nothing here writes a file. Both
front ends reach this module through the set records: the command line's ``sets`` family (core/tool/sets.py), and
the window's steps on sets of recordings.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class Reduced:
    """What the in-distribution check reads of each recording, on the processor, in the caller's row order: ``traces``
    (rows, a width of their own) float32, the recording's trace or what the set encoder makes of it (its element
    vector, ``set_records.element_rows``); ``offset`` (rows,), its mean, in the channel's units; ``log_scale`` (rows,),
    the log of its standard deviation (minus infinity for a constant recording); ``statistics``
    (rows, width), the chosen sets' numbers, in the order chosen; ``finite`` (rows,) bool, whether every frame of the
    recording, its offset, its log scale and every number are finite; and ``final`` (rows, variables), the state at its
    last frame, or empty, (rows, 0), where none is kept, as the element spread keeps none. The offset, the log scale,
    the numbers and the final states are float32. The names hold for one variable: for several, the element spread's
    rows (``set_records.element_rows``) are the encoder's inputs in their order cut at the last two columns, so that
    ``statistics`` holds the numbers, each variable's offset and every log scale but the last two, ``offset`` the
    next-to-last variable's log scale and ``log_scale`` the last one's."""
    traces: torch.Tensor
    offset: torch.Tensor
    log_scale: torch.Tensor
    statistics: torch.Tensor
    finite: torch.Tensor
    final: torch.Tensor
