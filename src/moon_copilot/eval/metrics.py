from __future__ import annotations

import math
from itertools import combinations, islice

import numpy as np
from scipy.stats import norm


def stationary_block_bootstrap_p05(
    pnls: np.ndarray,
    expected_block_len: float = 10.0,
    n_boot: int = 2000,
    seed: int = 42,
) -> float:
    """Politis-Romano stationary block bootstrap 5th-percentile lower bound on mean PnL."""
    if not math.isfinite(expected_block_len) or expected_block_len <= 0.0:
        raise ValueError(f"expected_block_len must be finite and > 0, got {expected_block_len}")
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")

    arr = np.asarray(pnls, dtype=np.float64)
    clean = arr[np.isfinite(arr)]
    n = len(clean)
    if n == 0:
        return float("nan")
    if n == 1:
        return float(clean[0])

    p_stop = min(1.0, 1.0 / max(1.0, float(expected_block_len)))
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)

    if p_stop >= 1.0:
        chunk_size = max(1, min(n_boot, 2_000_000 // max(1, n)))
        offset = 0
        while offset < n_boot:
            m = min(chunk_size, n_boot - offset)
            idx = rng.integers(0, n, size=(m, n))
            means[offset : offset + m] = np.mean(clean[idx], axis=1)
            offset += m
        return float(np.percentile(means, 5.0))

    # Prefix sums over clean concatenated twice allow O(1) wrapped block-sum lookup.
    prefix2 = np.concatenate([[0.0], np.cumsum(np.concatenate([clean, clean]))])
    total_sum = float(prefix2[n])

    mean_blocks = n * p_stop
    cols = max(16, int(math.ceil(mean_blocks + 6.0 * math.sqrt(max(1.0, mean_blocks)) + 16)))
    chunk_size = max(1, min(n_boot, 2_000_000 // cols))

    offset = 0
    while offset < n_boot:
        m = min(chunk_size, n_boot - offset)
        lengths = rng.geometric(p_stop, size=(m, cols))
        while np.any(lengths.sum(axis=1) < n):
            extra_cols = max(16, cols // 4)
            lengths = np.hstack([lengths, rng.geometric(p_stop, size=(m, extra_cols))])

        cum = np.cumsum(lengths, axis=1)
        prev_cum = cum - lengths
        eff_len = np.minimum(lengths, np.maximum(0, n - prev_cum))
        starts = rng.integers(0, n, size=lengths.shape)
        q, r = np.divmod(eff_len, n)
        block_sums = q * total_sum + (prefix2[starts + r] - prefix2[starts])
        means[offset : offset + m] = block_sums.sum(axis=1) / float(n)
        offset += m

    return float(np.percentile(means, 5.0))


def per_event_sharpe(pnls: np.ndarray) -> float:
    """Compute non-annualized per-event Sharpe ratio across finite realized PnLs."""
    arr = np.asarray(pnls, dtype=np.float64)
    clean = arr[np.isfinite(arr)]
    if len(clean) < 2:
        return 0.0
    std = float(np.std(clean, ddof=1))
    if std <= 1e-12:
        return 0.0
    return float(np.mean(clean) / std)


def deflated_sharpe_ratio(
    sharpes_per_trial: np.ndarray,
    selected_idx: int,
    n_obs: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """Bailey-Lopez de Prado Deflated Sharpe Ratio on non-annualized per-event Sharpe."""
    arr = np.asarray(sharpes_per_trial, dtype=np.float64)
    if n_obs < 3 or len(arr) == 0:
        return 0.0
    if not (-len(arr) <= selected_idx < len(arr)):
        raise IndexError(f"selected_idx {selected_idx} out of bounds for {len(arr)} trials")

    sr_obs = float(arr[selected_idx])
    if not math.isfinite(sr_obs):
        return 0.0

    finite = arr[np.isfinite(arr)]
    n_trials = len(finite)
    if n_trials <= 1:
        sr_bench = 0.0
    else:
        sr_std = float(np.std(finite, ddof=1))
        euler_gamma = 0.5772156649
        z1 = float(norm.ppf(1.0 - 1.0 / n_trials))
        z2 = float(norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
        sr_bench = sr_std * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)

    var_num = max(0.0, 1.0 - skew * sr_obs + 0.25 * (kurtosis - 1.0) * sr_obs * sr_obs)
    se = math.sqrt(var_num / max(1, n_obs - 1))
    if se <= 1e-12:
        return 0.0
    return float(norm.cdf((sr_obs - sr_bench) / se))


def compute_pbo_from_matrix(fold_trial_sharpes: np.ndarray) -> float:
    """Probability of Backtest Overfitting (CSCV) across S partitions x N trials."""
    mat = np.asarray(fold_trial_sharpes, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"fold_trial_sharpes must be 2D, got shape {mat.shape}")
    s_rows, n_cols = mat.shape
    if s_rows < 2 or n_cols < 2:
        return 1.0
    if not np.all(np.isfinite(mat)):
        raise ValueError("fold_trial_sharpes must contain only finite values")

    half = s_rows // 2
    oos_count = s_rows - half
    total_sum = mat.sum(axis=0)
    comb_iter = combinations(range(s_rows), half)
    batch_size = 4096

    count_le_zero = 0
    total_combos = 0
    while True:
        batch = list(islice(comb_iter, batch_size))
        if not batch:
            break
        batch_idx = np.asarray(batch, dtype=np.intp)
        is_sum = mat[batch_idx].sum(axis=1)
        is_perf = is_sum / float(half)
        oos_perf = (total_sum - is_sum) / float(oos_count)

        best_col = np.argmax(is_perf, axis=1)
        best_oos = oos_perf[np.arange(len(best_col)), best_col][:, None]
        # Mid-rank handles ties deterministically without index-order bias.
        ranks = np.sum(oos_perf < best_oos, axis=1) + 0.5 * (
            np.sum(oos_perf == best_oos, axis=1) + 1.0
        )
        rel_rank = np.clip(ranks / (n_cols + 1.0), 1e-6, 1.0 - 1e-6)
        logits = np.log(rel_rank / (1.0 - rel_rank))
        count_le_zero += int(np.sum(logits <= 0.0))
        total_combos += len(best_col)

    return float(count_le_zero / total_combos)


def brier_skill_score(
    y_true: np.ndarray, probs: np.ndarray, base_probs: np.ndarray
) -> float:
    """Multiclass Brier Skill Score vs. fold-internal unconditional class frequencies."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    bp = np.asarray(base_probs, dtype=np.float64)
    if y.ndim != 1 or p.ndim != 2 or bp.shape != p.shape or len(y) != len(p):
        raise ValueError("Incompatible shapes for y_true, probs, and base_probs")
    n = len(y)
    if n == 0:
        return 0.0
    if np.any((y < 0) | (y >= p.shape[1])):
        raise ValueError("y_true labels must lie within [0, n_classes - 1]")

    onehot = np.zeros_like(p, dtype=np.float64)
    onehot[np.arange(n), y] = 1.0
    brier_model = float(np.mean(np.sum((p - onehot) ** 2, axis=1)))
    brier_base = float(np.mean(np.sum((bp - onehot) ** 2, axis=1)))
    if brier_base <= 1e-12:
        return 0.0
    return 1.0 - (brier_model / brier_base)
