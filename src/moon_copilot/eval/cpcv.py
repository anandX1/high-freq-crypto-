from __future__ import annotations

from itertools import combinations

import numpy as np


def _validate_event_intervals(
    entry_ts_ms: np.ndarray, exit_ts_ms: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    ent = np.asarray(entry_ts_ms, dtype=np.int64)
    ext = np.asarray(exit_ts_ms, dtype=np.int64)
    if ent.ndim != 1 or ext.ndim != 1:
        raise ValueError("entry_ts_ms and exit_ts_ms must be 1-dimensional arrays")
    if len(ent) != len(ext):
        raise ValueError(
            f"entry_ts_ms and exit_ts_ms must have identical length ({len(ent)} != {len(ext)})"
        )
    if len(ent) > 0 and np.any(ext < ent):
        raise ValueError("exit_ts_ms must be >= entry_ts_ms for all events")
    return ent, ext


def compute_uniqueness_and_neff(
    entry_ts_ms: np.ndarray, exit_ts_ms: np.ndarray
) -> tuple[np.ndarray, float]:
    """Compute Lopez de Prado average sample uniqueness and effective sample size N_eff."""
    ent, ext = _validate_event_intervals(entry_ts_ms, exit_ts_ms)
    n = len(ent)
    if n == 0:
        return np.empty(0, dtype=np.float64), 0.0

    # Ensure strictly positive interval span so zero-duration events retain well-defined density.
    ends = np.maximum(ent + 1, ext)

    all_t = np.concatenate([ent, ends])
    deltas = np.concatenate([np.ones(n, dtype=np.int64), -np.ones(n, dtype=np.int64)])
    sort_idx = np.argsort(all_t, kind="mergesort")
    sorted_t = all_t[sort_idx]
    sorted_d = deltas[sort_idx]

    is_new = np.empty(2 * n, dtype=bool)
    is_new[0] = True
    is_new[1:] = sorted_t[1:] != sorted_t[:-1]

    pts = sorted_t[is_new]
    grp_starts = np.flatnonzero(is_new)
    net_deltas = np.add.reduceat(sorted_d, grp_starts)
    conc = np.cumsum(net_deltas)[:-1].astype(np.float64)

    dt = np.diff(pts).astype(np.float64)
    inv_c = np.divide(1.0, conc, out=np.zeros_like(conc), where=conc > 0.0)
    cum_weighted = np.concatenate([[0.0], np.cumsum(dt * inv_c)])

    i_s = np.searchsorted(pts, ent)
    i_e = np.searchsorted(pts, ends)
    weights = (cum_weighted[i_e] - cum_weighted[i_s]) / (ends - ent).astype(np.float64)
    n_eff = float(np.sum(weights))
    return weights, n_eff


def generate_cpcv_splits(
    entry_ts_ms: np.ndarray,
    exit_ts_ms: np.ndarray,
    n_groups: int = 6,
    k_test: int = 2,
    embargo_ms: int = 1_800_000,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate Combinatorial Purged CV splits with full overlap purging and test-end embargo."""
    ent, ext = _validate_event_intervals(entry_ts_ms, exit_ts_ms)
    if n_groups < 2 or not (1 <= k_test < n_groups):
        raise ValueError(f"Invalid CPCV configuration: n_groups={n_groups}, k_test={k_test}")
    if embargo_ms < 0:
        raise ValueError(f"embargo_ms must be non-negative, got {embargo_ms}")

    n = len(ent)
    order = np.argsort(ent, kind="mergesort")
    groups = np.array_split(order, n_groups)
    splits: list[tuple[np.ndarray, np.ndarray]] = []

    for test_g_ids in combinations(range(n_groups), k_test):
        test_idx = np.concatenate([groups[g] for g in test_g_ids]).astype(np.int64)
        is_test = np.zeros(n, dtype=bool)
        if len(test_idx) > 0:
            is_test[test_idx] = True

        # Purge any training event intersecting [min_entry, max_exit + embargo] of each test group.
        keep_mask = ~is_test
        for g in test_g_ids:
            g_idx = groups[g]
            if len(g_idx) > 0:
                b_start = int(np.min(ent[g_idx]))
                b_end = int(np.max(ext[g_idx])) + embargo_ms
                keep_mask &= (ext < b_start) | (ent > b_end)

        # Preserve chronological order inside train_idx for inner chronological splits.
        train_idx = order[keep_mask[order]].astype(np.int64)
        splits.append((train_idx, test_idx))

    return splits
