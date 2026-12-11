import json
import time
from pathlib import Path

import numpy as np
import pytest

from moon_copilot.eval.cpcv import compute_uniqueness_and_neff, generate_cpcv_splits
from moon_copilot.eval.metrics import (
    brier_skill_score,
    compute_pbo_from_matrix,
    deflated_sharpe_ratio,
    per_event_sharpe,
    stationary_block_bootstrap_p05,
)
from moon_copilot.eval.model_runner import run_cpcv_lightgbm
from moon_copilot.eval.trial_ledger import append_trial_record


def test_cpcv_purges_every_overlapping_train_interval_and_applies_embargo():
    n = 120
    entry = np.arange(n, dtype=np.int64) * 600_000  # every 10m
    exit_ = entry + 1_800_000  # 30m duration -> overlaps neighbors
    embargo_ms = 600_000
    splits = generate_cpcv_splits(entry, exit_, n_groups=6, k_test=2, embargo_ms=embargo_ms)
    assert len(splits) == 15  # C(6, 2)

    for train_idx, test_idx in splits:
        assert len(np.intersect1d(train_idx, test_idx)) == 0
        for tr in train_idx:
            for te in test_idx:
                # No overlap between train [entry, exit] and test [entry, exit + embargo]
                no_overlap = (exit_[tr] < entry[te]) or (entry[tr] > exit_[te] + embargo_ms)
                assert no_overlap


def test_cpcv_boundary_touch_and_unsorted_timestamps_purge_cleanly():
    # 6 groups of 2 events each = 12 events; group 0=[0, 1000], group 1=[2000, 3000], ...
    entry = np.arange(12, dtype=np.int64) * 1_000_000
    exit_ = entry + 500_000
    # Make event 1 (last of group 0) touch start of group 1 exactly: exit_[1] == entry[2]
    exit_[1] = entry[2]
    # Make event 4 (first of group 2) start exactly on embargo boundary of group 1: entry[4] == exit_[3] + 100_000
    embargo_ms = 100_000
    exit_[3] = entry[4] - embargo_ms

    perm = np.array([7, 2, 11, 0, 5, 9, 1, 4, 8, 3, 10, 6])
    splits = generate_cpcv_splits(
        entry[perm], exit_[perm], n_groups=6, k_test=1, embargo_ms=embargo_ms
    )
    assert len(splits) == 6

    # Split testing group 1 (original indices 2, 3) must purge both original index 1 (touch) and 4 (embargo)
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(len(perm))
    g1_split = splits[1]
    train_orig = set(perm[g1_split[0]].tolist())
    test_orig = set(perm[g1_split[1]].tolist())
    assert test_orig == {2, 3}
    assert 1 not in train_orig
    assert 4 not in train_orig
    assert 0 in train_orig
    assert 5 in train_orig


def test_uniqueness_weights_and_neff_penalize_overlapping_labels():
    # 10 completely identical overlapping trades -> N_eff = 1.0 << 10
    entry = np.zeros(10, dtype=np.int64)
    exit_ = np.full(10, 1_800_000, dtype=np.int64)
    w, n_eff = compute_uniqueness_and_neff(entry, exit_)
    assert np.allclose(w, 0.1)
    assert n_eff == pytest.approx(1.0)

    # Disjoint trades -> weight = 1.0 each, N_eff = 3.0
    d_entry = np.array([0, 1000, 2000], dtype=np.int64)
    d_exit = np.array([1000, 2000, 3000], dtype=np.int64)
    dw, dn_eff = compute_uniqueness_and_neff(d_entry, d_exit)
    assert np.allclose(dw, 1.0)
    assert dn_eff == pytest.approx(3.0)

    # Partial 50% overlap -> weight = 0.75 each, N_eff = 1.5
    pw, pn_eff = compute_uniqueness_and_neff(
        np.array([0, 100], dtype=np.int64), np.array([200, 300], dtype=np.int64)
    )
    assert np.allclose(pw, [0.75, 0.75])
    assert pn_eff == pytest.approx(1.5)

    # Empty input -> empty array and 0.0
    ew, en_eff = compute_uniqueness_and_neff(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
    assert len(ew) == 0
    assert en_eff == 0.0


def test_metrics_dsr_pbo_bss_and_stationary_bootstrap():
    rng = np.random.default_rng(7)
    pnls = rng.normal(0.05, 0.5, size=300)
    p05 = stationary_block_bootstrap_p05(pnls, expected_block_len=10.0, n_boot=500, seed=7)
    p05_repeat = stationary_block_bootstrap_p05(pnls, expected_block_len=10.0, n_boot=500, seed=7)
    assert np.isfinite(p05)
    assert p05 == pytest.approx(p05_repeat)
    assert p05 < float(np.mean(pnls))

    # NaN values are ignored cleanly; empty array returns NaN; single value returns itself
    assert np.isnan(stationary_block_bootstrap_p05(np.array([np.nan, np.inf])))
    assert stationary_block_bootstrap_p05(np.array([0.42])) == pytest.approx(0.42)

    dsr_1 = deflated_sharpe_ratio(np.array([0.35]), selected_idx=0, n_obs=500)
    dsr_many = deflated_sharpe_ratio(np.array([0.05, 0.12, 0.35]), selected_idx=2, n_obs=500)
    assert 0.0 <= dsr_many <= 1.0
    assert dsr_many < dsr_1
    assert deflated_sharpe_ratio(np.array([0.5]), selected_idx=0, n_obs=2) == 0.0

    # 8 folds x 4 trials matrix where trial 0 always wins IS & OOS -> PBO = 0.0
    mat = np.array([[2.0, 0.1, -0.5, 0.2]] * 8)
    assert compute_pbo_from_matrix(mat) == pytest.approx(0.0)

    # Overfitted matrix: each half-sample winner loses on the opposite half -> PBO > 0.5
    overfit_mat = np.vstack(
        [
            np.array([[3.0, -3.0, 0.1, -0.1]] * 4),
            np.array([[-3.0, 3.0, -0.1, 0.1]] * 4),
        ]
    )
    assert compute_pbo_from_matrix(overfit_mat) > 0.5

    y_true = np.array([0, 1, 2, 0, 1, 2])
    probs_base = np.full((6, 3), 1 / 3)
    assert brier_skill_score(y_true, probs_base, probs_base) == pytest.approx(0.0)
    probs_perfect = np.eye(3, dtype=np.float64)[y_true]
    assert brier_skill_score(y_true, probs_perfect, probs_base) == pytest.approx(1.0)
    assert per_event_sharpe(np.array([1.0, 1.0, 1.0])) == 0.0


def test_pbo_15_fold_matrix_accuracy_and_speed():
    # 15 folds (C(6,2) CPCV) x 4 trials => C(15, 7) = 6,435 CSCV combinations
    mat_good = np.tile(np.array([1.8, 0.2, -0.3, 0.4]), (15, 1))
    t0 = time.perf_counter()
    pbo_good = compute_pbo_from_matrix(mat_good)
    elapsed = time.perf_counter() - t0
    assert pbo_good == pytest.approx(0.0)
    assert elapsed < 1.0

    mat_bad = np.vstack(
        [
            np.tile(np.array([4.0, -4.0, 0.2, -0.2]), (7, 1)),
            np.tile(np.array([-4.0, 4.0, -0.2, 0.2]), (8, 1)),
        ]
    )
    assert compute_pbo_from_matrix(mat_bad) > 0.5


def test_cpcv_lightgbm_handles_sparse_folds_and_returns_realized_ev_metrics():
    rng = np.random.default_rng(12)
    # n=240 ensures cal_idx (~45 rows) exceeds the 30-row Platt calibration threshold.
    n = 240
    X = rng.normal(size=(n, 8))
    # Inject NaN in feature column (like stale OI past 30m) to verify LightGBM NaN support
    X[5, 7] = np.nan
    score = X[:, 0] + 0.5 * X[:, 1]
    outcomes = np.where(score > 0.7, 2, np.where(score < -0.5, 0, 1)).astype(np.int8)
    pnls = np.where(outcomes == 2, 1.79, np.where(outcomes == 0, -1.01, -0.05))
    entry = np.arange(n, dtype=np.int64) * 1_800_000
    exit_ = entry + 1_800_000

    res = run_cpcv_lightgbm(X, outcomes, pnls, entry, exit_)
    assert res["n_events"] == n
    assert 0.0 < res["n_eff"] <= float(n)
    assert "realized_ev_mean" in res
    assert "bootstrap_p05_ev" in res
    assert "brier_skill_score" in res
    assert "target_recall" in res
    assert np.isfinite(res["brier_skill_score"])

    # Constant features (zero split gain) must also run without LightGBM/sklearn warnings.
    res_const = run_cpcv_lightgbm(np.zeros((n, 8)), outcomes, pnls, entry, exit_)
    assert res_const["n_events"] == n
    assert np.isfinite(res_const["brier_skill_score"])


def test_cpcv_lightgbm_sparse_missing_class_and_no_test_leakage():
    rng = np.random.default_rng(99)

    # 1. Too few rows per fold -> returns safe empty-fold summary without crash
    n_tiny = 30
    res_tiny = run_cpcv_lightgbm(
        rng.normal(size=(n_tiny, 8)),
        np.tile([0, 1, 2], 10).astype(np.int8),
        np.zeros(n_tiny, dtype=np.float64),
        np.arange(n_tiny, dtype=np.int64) * 1_800_000,
        np.arange(1, n_tiny + 1, dtype=np.int64) * 1_800_000,
    )
    assert res_tiny["n_taken"] == 0
    assert np.isnan(res_tiny["realized_ev_mean"])

    # 2. Missing class in calibration slice AND two-class dataset (only 0 and 2, no timeouts)
    # n=240 exercises both 2-class LightGBM and 2-class Platt calibration cleanly.
    n = 240
    X = rng.normal(size=(n, 8))
    score = X[:, 0]
    outcomes_2cls = np.where(score > 0.2, 2, 0).astype(np.int8)
    pnls_2cls = np.where(outcomes_2cls == 2, 1.79, -1.01)
    entry = np.arange(n, dtype=np.int64) * 1_800_000
    exit_ = entry + 1_800_000
    res_2cls = run_cpcv_lightgbm(X, outcomes_2cls, pnls_2cls, entry, exit_)
    assert res_2cls["n_events"] == n
    assert np.isfinite(res_2cls["brier_skill_score"])

    # Invalid interval exit < entry on a valid event must raise ValueError
    with pytest.raises(ValueError, match="exit_ts_ms"):
        run_cpcv_lightgbm(
            X[:10],
            np.zeros(10, dtype=np.int8),
            np.zeros(10, dtype=np.float64),
            np.full(10, 1000, dtype=np.int64),
            np.full(10, 500, dtype=np.int64),
        )

    # 3. Missing class in core slice (class 2 only appears in late rows) + zero test leakage:
    # With n_groups=2, k_test=1:
    # - Group 0 (first 60) has only classes {0, 1} and negative PnLs (-1.01).
    # - Group 1 (last 60) has only class {2} and huge PnL (+1000.0).
    # Fold 0 trains on Group 0 and tests on Group 1 -> must take 0 trades (no leakage of +1000.0).
    # Fold 1 has only 1 class in Group 1 train -> must skip cleanly without crash.
    n_leak = 120
    X_leak = rng.normal(size=(n_leak, 8))
    outcomes_leak = np.tile([0, 1], n_leak // 2).astype(np.int8)
    pnls_leak = np.full(n_leak, -1.01, dtype=np.float64)
    outcomes_leak[n_leak // 2 :] = 2
    pnls_leak[n_leak // 2 :] = 1000.0
    ent_leak = np.arange(n_leak, dtype=np.int64) * 1_800_000
    ext_leak = ent_leak + 1_800_000

    res_strict = run_cpcv_lightgbm(
        X_leak, outcomes_leak, pnls_leak, ent_leak, ext_leak, n_groups=2, k_test=1
    )
    assert res_strict["n_events"] == n_leak
    assert res_strict["n_taken"] == 0
    assert np.isfinite(res_strict["brier_skill_score"])

    # Also verify sparse-core fallback across standard 6-group CPCV when class 2 only appears late.
    res_late_cls = run_cpcv_lightgbm(X_leak, outcomes_leak, pnls_leak, ent_leak, ext_leak)
    assert res_late_cls["n_events"] == n_leak
    assert np.isfinite(res_late_cls["brier_skill_score"])


def test_run_cpcv_lightgbm_sorts_chronologically_and_filters_invalid_events():
    rng = np.random.default_rng(21)
    n = 180
    X = rng.normal(size=(n, 8))
    score = X[:, 0] + 0.5 * X[:, 1]
    outcomes = np.where(score > 0.7, 2, np.where(score < -0.5, 0, 1)).astype(np.int8)
    pnls = np.where(outcomes == 2, 1.79, np.where(outcomes == 0, -1.01, -0.05))
    entry = np.arange(n, dtype=np.int64) * 1_800_000
    exit_ = entry + 1_800_000

    # Add two invalid / unsimulated events (outcome == -1, pnl == NaN)
    X_full = np.vstack([X, rng.normal(size=(2, 8))])
    out_full = np.concatenate([outcomes, np.array([-1, 1], dtype=np.int8)])
    pnl_full = np.concatenate([pnls, np.array([np.nan, np.nan])])
    ent_full = np.concatenate([entry, np.array([999_000_000, 1_000_000_000], dtype=np.int64)])
    ext_full = np.concatenate([exit_, np.array([-1, 1_001_800_000], dtype=np.int64)])

    res_sorted = run_cpcv_lightgbm(X_full, out_full, pnl_full, ent_full, ext_full)

    perm = rng.permutation(len(out_full))
    res_shuffled = run_cpcv_lightgbm(
        X_full[perm], out_full[perm], pnl_full[perm], ent_full[perm], ext_full[perm]
    )

    assert res_sorted["n_events"] == n
    assert res_shuffled["n_events"] == n
    assert res_shuffled["n_eff"] == pytest.approx(res_sorted["n_eff"])
    assert res_shuffled["n_taken"] == res_sorted["n_taken"]
    assert res_shuffled["brier_skill_score"] == pytest.approx(res_sorted["brier_skill_score"])
    assert res_shuffled["target_recall"] == pytest.approx(res_sorted["target_recall"])
    assert res_shuffled["oos_sharpe"] == pytest.approx(res_sorted["oos_sharpe"])
    assert np.allclose(res_shuffled["fold_sharpes"], res_sorted["fold_sharpes"])
    if np.isfinite(res_sorted["realized_ev_mean"]):
        assert res_shuffled["realized_ev_mean"] == pytest.approx(res_sorted["realized_ev_mean"])
        assert res_shuffled["bootstrap_p05_ev"] == pytest.approx(res_sorted["bootstrap_p05_ev"])


def test_trial_ledger_appends_monotonically(tmp_path: Path):
    lp = tmp_path / "trial_ledger.jsonl"
    assert append_trial_record(lp, {"trial_name": "gate1a_btc_30m", "sharpe": 0.1}) == 1
    assert append_trial_record(lp, {"trial_name": "gate1a_stress", "sharpe": 0.05}) == 2
    assert append_trial_record(lp, {"trial_name": "gate1a_nan", "sharpe": float("nan")}) == 3

    lines = lp.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    records = [json.loads(line) for line in lines]
    assert [r["trial_id"] for r in records] == [1, 2, 3]
    assert all("recorded_utc" in r for r in records)
    assert records[2]["sharpe"] is None
