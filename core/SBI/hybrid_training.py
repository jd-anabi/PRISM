"""The flow a set posterior is trained with: sbi's neural spline flow (``FLOW``: 128 hidden features, 8 transforms, 10
bins), and its building on an embedding handed in (``build_flow``): by ``posterior_nn``, with no standardisation of its
own, on the processor, then moved to the device. The set records build a set posterior's flow here
(core/SBI/set_records.py, ``build_networks``), with no embedding of its own, conditioned on the set encoder's
representation; the set trainer and the set records write ``FLOW`` among a training's settings and a set posterior's
record.

Nothing here writes a file.
"""
from __future__ import annotations

import torch
from sbi.neural_nets import posterior_nn
from torch import nn

#: The posterior's flow: sbi's neural spline flow, as ``posterior_nn`` takes it.
FLOW = dict(model="nsf", hidden_features=128, num_transforms=8, num_bins=10)


def build_flow(embedding: nn.Module, theta: torch.Tensor, x: torch.Tensor, flow: dict, device) -> nn.Module:
    """The flow ``flow`` (as ``posterior_nn`` takes it), ``embedding`` its embedding and no standardisation of its own,
    built on the processor from the coordinates ``theta`` (rows, parameters) and the flat inputs ``x`` the embedding
    reads, one row for each, and moved to ``device``; the embedding is moved to the processor first."""
    embedding.cpu()
    build = posterior_nn(z_score_theta="none", z_score_x="none", embedding_net=embedding, **flow)
    return build(theta.to("cpu", torch.float32), x.to("cpu", torch.float32)).to(device)
