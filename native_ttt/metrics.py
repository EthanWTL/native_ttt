"""Readout metrics for the long-horizon experiment."""

import numpy as np
import torch


def probe_steps(horizon):
    return [k for k in range(horizon + 1) if k <= 100 or k % 5 == 0 or k == horizon]


def belief(x, templates):
    """Fit x ≈ sum_i p_i T_i with sum p_i = 1. The scores are not probabilities."""
    basis = (templates[1:] - templates[:1]).flatten(1)
    residual = (x - templates[:1]).flatten(1)
    coeff = torch.linalg.solve(basis @ basis.T, basis @ residual.T).T
    return torch.cat([1 - coeff.sum(1, keepdim=True), coeff], 1)


def summarize(paths):
    """Combine complete, non-overlapping episode shards on the same probe grid."""
    read_hits, sample_hits = [], []
    probes = None
    for path in paths:
        with np.load(path) as r:
            grid = r["probe_k"]
            if (int(r["k_done"]) != int(grid[-1]) or not np.array_equal(grid, probe_steps(int(grid[-1])))
                    or (probes is not None and not np.array_equal(probes, grid))):
                raise ValueError(f"Incomplete or inconsistent probe grid in {path}")
            probes = grid
            truth = r["gt"][:, probes]
            b, d = r["belief"], r["hdist"]
            if b.shape != (*truth.shape, 5) or d.shape != b.shape or not (np.isfinite(b).all() and np.isfinite(d).all()):
                raise ValueError(f"Invalid probe results in {path}")
            read_hits.append(b.argmax(-1) == truth)
            sample_hits.append(d.argmin(-1) == truth)
    reads, samples = np.concatenate(read_hits), np.concatenate(sample_hits)
    return {
        "episodes": len(reads), "horizon": int(probes[-1]), "probes_per_episode": len(probes),
        "total": reads.size, "read_correct": int(reads.sum()), "sample_correct": int(samples.sum()),
        "final_read_correct": int(reads[:, -1].sum()), "final_sample_correct": int(samples[:, -1].sum()),
        "probe_k": probes.tolist(), "read_hits": reads.sum(0).tolist(), "sample_hits": samples.sum(0).tolist(),
    }
