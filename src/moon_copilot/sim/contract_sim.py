from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

OUTCOME_BUST = 0
OUTCOME_TIMEOUT = 1
OUTCOME_TARGET = 2


@dataclass(frozen=True)
class ContractParams:
    """Parameters governing Moon.com's continuous-barrier, time-truncated contract."""

    target_g: float = 2.0
    horizon_sec: int = 1800
    fee_open: float = 0.01
    fee_perf: float = 0.10
    fee_inside: bool = False
    d_entry: float = 0.0
    d_exit: float = 0.0
    manual_close: bool = False
    p_miss: float = 0.05
    basis_stress: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.target_g) or self.target_g <= 0.0:
            raise ValueError(f"target_g must be finite and > 0, got {self.target_g}")
        if self.horizon_sec <= 0:
            raise ValueError(f"horizon_sec must be > 0, got {self.horizon_sec}")
        if not math.isfinite(self.fee_open) or not (0.0 <= self.fee_open < 1.0):
            raise ValueError(f"fee_open must be in [0, 1), got {self.fee_open}")
        if not math.isfinite(self.fee_perf) or not (0.0 <= self.fee_perf < 1.0):
            raise ValueError(f"fee_perf must be in [0, 1), got {self.fee_perf}")
        if not math.isfinite(self.d_entry) or self.d_entry < 0.0:
            raise ValueError(f"d_entry must be finite and >= 0, got {self.d_entry}")
        if not math.isfinite(self.d_exit) or self.d_exit < 0.0:
            raise ValueError(f"d_exit must be finite and >= 0, got {self.d_exit}")
        if not math.isfinite(self.basis_stress) or self.basis_stress < 0.0:
            raise ValueError(f"basis_stress must be finite and >= 0, got {self.basis_stress}")
        if not math.isfinite(self.p_miss) or not (0.0 <= self.p_miss <= 1.0):
            raise ValueError(f"p_miss must be in [0, 1], got {self.p_miss}")


@njit
def _is_monotonic_non_decreasing(arr: np.ndarray) -> bool:
    for i in range(1, len(arr)):
        if arr[i] < arr[i - 1]:
            return False
    return True


@njit
def _net_pnl(r_gross: float, fee_open: float, fee_perf: float, fee_inside: bool) -> float:
    if np.isnan(r_gross):
        return np.nan
    scale = (1.0 - fee_open) if fee_inside else 1.0
    if r_gross > 0.0:
        return scale * (1.0 - fee_perf) * r_gross - fee_open
    clipped = r_gross if r_gross > -1.0 else -1.0
    return scale * clipped - fee_open


@njit
def _mark_to_market_pnl(
    p_exit: float,
    p_entry: float,
    side: int,
    lev: float,
    d_exit: float,
    fee_open: float,
    fee_perf: float,
    fee_inside: bool,
) -> float:
    r_price = ((p_exit / p_entry) - 1.0) * side
    r_gross = lev * (r_price - d_exit)
    return _net_pnl(r_gross, fee_open, fee_perf, fee_inside)


@njit
def _simulate_kernel(
    ts_1s: np.ndarray,
    high_1s: np.ndarray,
    low_1s: np.ndarray,
    close_1s: np.ndarray,
    decision_ts_ms: np.ndarray,
    sides: np.ndarray,
    leverages: np.ndarray,
    delay_entry_ms: np.ndarray,
    delay_exit_ms: np.ndarray,
    miss_flags: np.ndarray,
    target_g: float,
    horizon_ms: int,
    fee_open: float,
    fee_perf: float,
    fee_inside: bool,
    d_entry: float,
    d_exit: float,
    manual_close: bool,
    basis_stress: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_ev = len(decision_ts_ms)
    outcomes = np.full(n_ev, -1, dtype=np.int8)
    pnls = np.full(n_ev, np.nan, dtype=np.float64)
    exit_ts = np.full(n_ev, -1, dtype=np.int64)
    n_bars = len(ts_1s)
    if n_bars == 0 or n_ev == 0:
        return outcomes, pnls, exit_ts

    bust_pnl = -1.0 if fee_inside else -(1.0 + fee_open)

    for idx in range(n_ev):
        lev = float(leverages[idx])
        if lev <= 0.0:
            continue
        side = int(sides[idx])
        entry_target_ms = decision_ts_ms[idx] + delay_entry_ms[idx]
        i0 = np.searchsorted(ts_1s, entry_target_ms)
        if i0 >= n_bars:
            continue

        ref_entry = close_1s[i0]
        if not np.isfinite(ref_entry) or ref_entry <= 0.0:
            continue

        if side == 1:
            p_entry = ref_entry * (1.0 + d_entry + basis_stress)
            bust_px = p_entry * (1.0 - 1.0 / lev)
            tp_px = p_entry * (1.0 + target_g / lev)
        else:
            p_entry = ref_entry * (1.0 - d_entry - basis_stress)
            if not np.isfinite(p_entry) or p_entry <= 0.0:
                continue
            bust_px = p_entry * (1.0 + 1.0 / lev)
            tp_px = p_entry * (1.0 - target_g / lev)

        end_ms = ts_1s[i0] + horizon_ms
        # Right-bound - 1 ensures we never inspect a bar strictly beyond ts_1s[i0] + horizon_ms across gaps.
        i_end = np.searchsorted(ts_1s, end_ms, side="right") - 1
        if i_end < i0:
            i_end = i0

        tp_triggered_ms = -1
        target_exit_ms = -1
        resolved = False

        for j in range(i0 + 1, i_end + 1):
            hi = high_1s[j]
            lo = low_1s[j]

            # Same-second Bust-first tie resolution (and Bust during manual delay_exit_ms).
            hit_bust = (lo <= bust_px) if side == 1 else (hi >= bust_px)
            if hit_bust:
                outcomes[idx] = OUTCOME_BUST
                pnls[idx] = bust_pnl
                exit_ts[idx] = ts_1s[j]
                resolved = True
                break

            if not manual_close:
                hit_tp = (hi >= tp_px) if side == 1 else (lo <= tp_px)
                if hit_tp:
                    r_gross = target_g - lev * d_exit
                    outcomes[idx] = OUTCOME_TARGET
                    pnls[idx] = _net_pnl(r_gross, fee_open, fee_perf, fee_inside)
                    exit_ts[idx] = ts_1s[j]
                    resolved = True
                    break
            else:
                if tp_triggered_ms == -1 and not miss_flags[idx]:
                    hit_tp = (hi >= tp_px) if side == 1 else (lo <= tp_px)
                    if hit_tp:
                        tp_triggered_ms = ts_1s[j]
                        target_exit_ms = tp_triggered_ms + delay_exit_ms[idx]
                if tp_triggered_ms != -1 and ts_1s[j] >= target_exit_ms:
                    outcomes[idx] = OUTCOME_TARGET
                    pnls[idx] = _mark_to_market_pnl(
                        close_1s[j], p_entry, side, lev, d_exit, fee_open, fee_perf, fee_inside
                    )
                    exit_ts[idx] = ts_1s[j]
                    resolved = True
                    break

        if not resolved:
            outcomes[idx] = OUTCOME_TIMEOUT
            pnls[idx] = _mark_to_market_pnl(
                close_1s[i_end], p_entry, side, lev, d_exit, fee_open, fee_perf, fee_inside
            )
            exit_ts[idx] = ts_1s[i_end]

    return outcomes, pnls, exit_ts


def simulate_events_1s(
    ts_1s: np.ndarray,
    high_1s: np.ndarray,
    low_1s: np.ndarray,
    close_1s: np.ndarray,
    decision_ts_ms: np.ndarray,
    sides: np.ndarray,
    leverages: np.ndarray,
    delay_entry_ms: np.ndarray,
    delay_exit_ms: np.ndarray,
    miss_flags: np.ndarray,
    params: ContractParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate continuous 1s barrier paths for directional events under Moon.com contract rules."""
    ts_arr = np.ascontiguousarray(ts_1s, dtype=np.int64)
    hi_arr = np.ascontiguousarray(high_1s, dtype=np.float64)
    lo_arr = np.ascontiguousarray(low_1s, dtype=np.float64)
    cl_arr = np.ascontiguousarray(close_1s, dtype=np.float64)
    if not (ts_arr.ndim == hi_arr.ndim == lo_arr.ndim == cl_arr.ndim == 1):
        raise ValueError("1s market arrays must be 1-dimensional")
    if not (len(ts_arr) == len(hi_arr) == len(lo_arr) == len(cl_arr)):
        raise ValueError("1s market arrays must have identical length")
    if len(ts_arr) > 1 and not _is_monotonic_non_decreasing(ts_arr):
        raise ValueError("ts_1s must be sorted in non-decreasing order")

    dec_arr = np.ascontiguousarray(decision_ts_ms, dtype=np.int64)
    side_arr = np.ascontiguousarray(sides, dtype=np.int8)
    lev_arr = np.ascontiguousarray(leverages, dtype=np.int32)
    dent_arr = np.ascontiguousarray(delay_entry_ms, dtype=np.int64)
    dext_arr = np.ascontiguousarray(delay_exit_ms, dtype=np.int64)
    miss_arr = np.ascontiguousarray(miss_flags, dtype=np.bool_)
    if not (
        dec_arr.ndim
        == side_arr.ndim
        == lev_arr.ndim
        == dent_arr.ndim
        == dext_arr.ndim
        == miss_arr.ndim
        == 1
    ):
        raise ValueError("Event arrays must be 1-dimensional")
    n_ev = len(dec_arr)
    if not (
        n_ev
        == len(side_arr)
        == len(lev_arr)
        == len(dent_arr)
        == len(dext_arr)
        == len(miss_arr)
    ):
        raise ValueError("Event arrays must have identical length")
    if n_ev > 0:
        if np.any((side_arr != 1) & (side_arr != -1)):
            raise ValueError("sides must contain only +1 or -1")
        if np.any(dent_arr < 0) or np.any(dext_arr < 0):
            raise ValueError("delay_entry_ms and delay_exit_ms must be non-negative")

    return _simulate_kernel(
        ts_arr,
        hi_arr,
        lo_arr,
        cl_arr,
        dec_arr,
        side_arr,
        lev_arr,
        dent_arr,
        dext_arr,
        miss_arr,
        float(params.target_g),
        int(params.horizon_sec * 1000),
        float(params.fee_open),
        float(params.fee_perf),
        bool(params.fee_inside),
        float(params.d_entry),
        float(params.d_exit),
        bool(params.manual_close),
        float(params.basis_stress),
    )


def apply_india_tax_regime(pnls: np.ndarray, regime: str) -> np.ndarray:
    """Apply India tax sensitivity regime ('zero', 'net_30', 'gross_30_no_offset') to realized PnLs."""
    arr = np.asarray(pnls, dtype=np.float64)
    if regime == "zero":
        return arr.copy()
    if regime == "net_30":
        # Taxes aggregate positive net portfolio winnings; scaling preserves per-trade EV reduction when net sum > 0.
        total = float(np.nansum(arr))
        return arr * 0.70 if total > 0.0 else arr.copy()
    if regime == "gross_30_no_offset":
        return np.where(arr > 0.0, arr * 0.70, arr)
    raise ValueError(f"Unknown tax regime: {regime}")
