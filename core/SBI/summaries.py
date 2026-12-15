"""Summary statistics glue: the hand-made statistics of a batch of spontaneous traces (``gen_stats``), which the
features set of the sets of recordings (``statistic_sets``) computes. A sub-batch's memory goes back through the memory
planner (``core.SBI.memory``).
"""
import torch

from core.SBI import memory, statistics


def gen_stats(x_spont: torch.Tensor, dt: float | torch.Tensor,
              band_halfwidth: int = 2, bp_lo: float = 0.5, bp_hi: float = 1.5, slow_env_frac: float = 0.15,
              device: torch.device = torch.device('cpu'), stats_batch_size: int = 256) -> torch.Tensor:
    """
    Compute the summary-statistics block, in sub-batches on ``device`` (GPU FFT throughput without
    OOM on large inputs; each sub-batch result moves to CPU immediately).

    :param x_spont: unforced (spontaneous) trajectories, shape (B, n), on CPU.
    :param dt: time-step resolution in cell time units, scalar or (B,) tensor.
    :param band_halfwidth: spectral band half-width in FFT bins (B7 / E2 harmonic powers).
    :param bp_lo: envelope band-pass lower edge as a fraction of the centre frequency; ``bp_hi``
        the upper edge; ``slow_env_frac`` the slow-envelope low-pass cutoff as a fraction of f_peak.
    :return: ``[features | valid flags]``, shape (batch, len(FEATURE_LABELS) + len(VALID_FLAG_LABELS)) -- the
        features followed by the binary companion channels saying which are real measurements rather than
        substituted sentinels (statistics.derive_valid_flags).
    """
    total = x_spont.shape[0]
    results = []
    for start in range(0, total, stats_batch_size):
        end = min(start + stats_batch_size, total)
        xs_sub = x_spont[start:end].to(device)
        dt_sub = dt[start:end].to(device) if isinstance(dt, torch.Tensor) and dt.dim() > 0 else dt
        stats = statistics.SummaryStatistics(
            xs_sub, dt_sub,
            band_halfwidth=band_halfwidth, bp_lo=bp_lo, bp_hi=bp_hi, slow_env_frac=slow_env_frac,
        )
        result = stats.compute_statistics()
        results.append(result.cpu())
        del stats, xs_sub, result
        # plans OFF: this loop's whole point is intra-batch cuFFT plan reuse across sub-batches; the
        # planner's release drops no captured graph either. Guarded all the same -- an empty_cache()
        # that raises must not take the run down (2026-08-27).
        memory.release_device_memory(device, plans=False)
    feats = torch.cat(results, dim=0)
    # [features | valid flags], appended HERE, at the block's single source, so no reader of the block can read the
    # features without the flags that say which of them were measured.
    return torch.cat([feats, statistics.derive_valid_flags(feats, dt)], dim=-1)
