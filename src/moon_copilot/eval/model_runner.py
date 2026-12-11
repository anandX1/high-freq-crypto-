from __future__ import annotations

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression

from moon_copilot.eval.cpcv import compute_uniqueness_and_neff, generate_cpcv_splits
from moon_copilot.eval.metrics import (
    brier_skill_score,
    per_event_sharpe,
    stationary_block_bootstrap_p05,
)
from moon_copilot.sim.contract_sim import OUTCOME_BUST, OUTCOME_TARGET, OUTCOME_TIMEOUT


def _scatter_class_probs(raw: np.ndarray, classes: np.ndarray) -> np.ndarray:
    cls_int = np.asarray(classes, dtype=np.int64)
    if len(cls_int) == 3 and np.array_equal(cls_int, np.array([0, 1, 2])):
        return np.asarray(raw, dtype=np.float64)
    out = np.zeros((len(raw), 3), dtype=np.float64)
    out[:, cls_int] = raw
    return out


def _fit_lgbm_fold(
    X_core: np.ndarray, y_core: np.ndarray, sample_weight: np.ndarray, seed: int
) -> lgb.LGBMClassifier:
    n_classes = len(np.unique(y_core))
    kwargs: dict[str, object] = {
        "objective": "binary" if n_classes == 2 else "multiclass",
        "n_estimators": 120,
        "learning_rate": 0.04,
        "num_leaves": 15,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": seed,
        "verbose": -1,
    }
    if n_classes >= 3:
        kwargs["num_class"] = n_classes
    clf = lgb.LGBMClassifier(**kwargs)
    clf.fit(X_core, y_core, sample_weight=sample_weight)
    return clf


def _fit_fold_platt_calibrator(
    raw_probs: np.ndarray, y_cal: np.ndarray, trained_classes: np.ndarray
) -> tuple[LogisticRegression, np.ndarray] | None:
    present = np.unique(y_cal)
    if len(y_cal) < 30 or len(present) < 2 or not np.array_equal(present, trained_classes):
        return None
    cols = np.asarray(trained_classes, dtype=np.int64)
    eps = 1e-6
    logits = np.log(np.clip(raw_probs[:, cols], eps, 1.0 - eps))
    # Omit C to avoid sklearn 1.10+ FutureWarning while keeping default L2 strength (1.0).
    lr = LogisticRegression(max_iter=1000)
    lr.fit(logits, y_cal)
    return lr, cols


def _apply_calibrator(
    cal: tuple[LogisticRegression, np.ndarray] | None, raw_probs: np.ndarray
) -> np.ndarray:
    if cal is None:
        return raw_probs
    lr, cols = cal
    eps = 1e-6
    logits = np.log(np.clip(raw_probs[:, cols], eps, 1.0 - eps))
    calibrated = lr.predict_proba(logits)
    return _scatter_class_probs(calibrated, np.asarray(lr.classes_, dtype=np.int64))


def _empty_eval_result(n_events: int, n_eff: float) -> dict:
    return {
        "n_events": n_events,
        "n_eff": float(n_eff),
        "n_taken": 0,
        "realized_ev_mean": float("nan"),
        "bootstrap_p05_ev": float("nan"),
        "brier_skill_score": float("nan"),
        "target_recall": 0.0,
        "fold_sharpes": np.array([0.0], dtype=np.float64),
        "oos_sharpe": 0.0,
    }


def run_cpcv_lightgbm(
    X: np.ndarray,
    outcomes: np.ndarray,
    pnls: np.ndarray,
    entry_ts_ms: np.ndarray,
    exit_ts_ms: np.ndarray,
    n_groups: int = 6,
    k_test: int = 2,
    embargo_ms: int = 1_800_000,
    seed: int = 42,
) -> dict:
    """Run purged/embargoed CPCV with 3-class LightGBM, fold-internal EV gating, and realized-PnL metrics."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(outcomes, dtype=np.int64)
    pnl_arr = np.asarray(pnls, dtype=np.float64)
    ent_arr = np.asarray(entry_ts_ms, dtype=np.int64)
    ext_arr = np.asarray(exit_ts_ms, dtype=np.int64)

    if X_arr.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X_arr.shape}")
    if not (len(X_arr) == len(y_arr) == len(pnl_arr) == len(ent_arr) == len(ext_arr)):
        raise ValueError("All event arrays must have identical length")

    valid_mask = (y_arr >= 0) & (y_arr <= 2) & np.isfinite(pnl_arr)
    if not np.any(valid_mask):
        return _empty_eval_result(0, 0.0)

    order = np.argsort(ent_arr[valid_mask], kind="mergesort")
    X_v = X_arr[valid_mask][order]
    y_v = y_arr[valid_mask][order]
    pnl_v = pnl_arr[valid_mask][order]
    ent_v = ent_arr[valid_mask][order]
    ext_v = ext_arr[valid_mask][order]

    _, n_eff = compute_uniqueness_and_neff(ent_v, ext_v)
    splits = generate_cpcv_splits(
        ent_v, ext_v, n_groups=n_groups, k_test=k_test, embargo_ms=embargo_ms
    )

    oos_probs_list: list[np.ndarray] = []
    oos_base_list: list[np.ndarray] = []
    oos_y_list: list[np.ndarray] = []
    oos_taken_pnls: list[np.ndarray] = []
    fold_sharpes: list[float] = []

    for f_idx, (tr_idx, te_idx) in enumerate(splits):
        tr_classes = np.unique(y_v[tr_idx])
        if len(tr_idx) < 40 or len(te_idx) < 5 or len(tr_classes) < 2:
            continue

        # Split training fold chronologically 75% core-fit / 25% inner-OOF calibration.
        cut = int(len(tr_idx) * 0.75)
        core_idx = tr_idx[:cut]
        cal_idx = tr_idx[cut:]
        use_inner_cal = len(cal_idx) >= 15 and np.array_equal(np.unique(y_v[core_idx]), tr_classes)
        if not use_inner_cal:
            core_idx = tr_idx

        # Compute uniqueness strictly inside core_idx so sample weights never depend on purged/test exits.
        core_weights, _ = compute_uniqueness_and_neff(ent_v[core_idx], ext_v[core_idx])
        clf = _fit_lgbm_fold(X_v[core_idx], y_v[core_idx], core_weights, seed=seed + f_idx)
        clf_classes = np.asarray(clf.classes_, dtype=np.int64)

        cal = None
        if use_inner_cal:
            cal_raw = _scatter_class_probs(clf.predict_proba(X_v[cal_idx]), clf_classes)
            cal = _fit_fold_platt_calibrator(cal_raw, y_v[cal_idx], clf_classes)

        te_raw = _scatter_class_probs(clf.predict_proba(X_v[te_idx]), clf_classes)
        te_probs = _apply_calibrator(cal, te_raw)

        # Fold-internal outcome expectations strictly from tr_idx (zero test leakage).
        y_tr = y_v[tr_idx]
        p_tr = pnl_v[tr_idx]
        e_target = (
            float(np.mean(p_tr[y_tr == OUTCOME_TARGET]))
            if np.any(y_tr == OUTCOME_TARGET)
            else 0.0
        )
        e_timeout = (
            float(np.mean(p_tr[y_tr == OUTCOME_TIMEOUT]))
            if np.any(y_tr == OUTCOME_TIMEOUT)
            else 0.0
        )
        e_bust = (
            float(np.mean(p_tr[y_tr == OUTCOME_BUST]))
            if np.any(y_tr == OUTCOME_BUST)
            else -1.01
        )

        ev_hat = (
            te_probs[:, OUTCOME_BUST] * e_bust
            + te_probs[:, OUTCOME_TIMEOUT] * e_timeout
            + te_probs[:, OUTCOME_TARGET] * e_target
        )
        taken_mask = ev_hat > 0.0
        taken_pnls = pnl_v[te_idx][taken_mask]

        base_freq = np.bincount(y_tr, minlength=3) / float(len(y_tr))
        oos_probs_list.append(te_probs)
        oos_base_list.append(np.tile(base_freq, (len(te_idx), 1)))
        oos_y_list.append(y_v[te_idx])
        oos_taken_pnls.append(taken_pnls)
        fold_sharpes.append(per_event_sharpe(taken_pnls) if len(taken_pnls) >= 5 else 0.0)

    if not oos_y_list:
        return _empty_eval_result(int(len(y_v)), n_eff)

    all_probs = np.vstack(oos_probs_list)
    all_base = np.vstack(oos_base_list)
    all_y = np.concatenate(oos_y_list)
    all_taken = np.concatenate(oos_taken_pnls) if oos_taken_pnls else np.empty(0, dtype=np.float64)

    pred_cls = np.argmax(all_probs, axis=1)
    target_mask = all_y == OUTCOME_TARGET
    target_recall = (
        float(np.mean(pred_cls[target_mask] == OUTCOME_TARGET)) if np.any(target_mask) else 0.0
    )

    return {
        "n_events": int(len(y_v)),
        "n_eff": float(n_eff),
        "n_taken": int(len(all_taken)),
        "realized_ev_mean": float(np.mean(all_taken)) if len(all_taken) > 0 else float("nan"),
        "bootstrap_p05_ev": (
            stationary_block_bootstrap_p05(all_taken) if len(all_taken) > 5 else float("nan")
        ),
        "brier_skill_score": brier_skill_score(all_y, all_probs, all_base),
        "target_recall": target_recall,
        "fold_sharpes": np.asarray(fold_sharpes, dtype=np.float64),
        "oos_sharpe": per_event_sharpe(all_taken),
    }
