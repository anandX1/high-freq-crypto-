from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

OUTCOME_SL = 0
OUTCOME_TIMEOUT = 1
OUTCOME_TP = 2


@dataclass(frozen=True)
class FuturesContractParams:
    """Parameters governing ATR-scaled triple-barrier USD-M perpetual futures simulation."""

    k_tp: float = 2.0
    k_sl: float = 1.0
    horizon_sec: int = 1800
    cost_entry: float = 0.0007
    cost_exit_tp: float = 0.0007
    cost_exit_sl: float = 0.0007
    cost_exit_timeout: float = 0.0007
    risk_per_trade: float = 0.005
    min_leverage: float = 1.0
    max_leverage: float = 5.0
    basis_stress: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.k_tp) or self.k_tp <= 0.0:
            raise ValueError(f"k_tp must be finite and > 0, got {self.k_tp}")
        if not math.isfinite(self.k_sl) or self.k_sl <= 0.0:
            raise ValueError(f"k_sl must be finite and > 0, got {self.k_sl}")
        if (
            isinstance(self.horizon_sec, bool)
            or not math.isfinite(self.horizon_sec)
            or self.horizon_sec <= 0
        ):
            raise ValueError(f"horizon_sec must be > 0, got {self.horizon_sec}")
        for name, val in (
            ("cost_entry", self.cost_entry),
            ("cost_exit_tp", self.cost_exit_tp),
            ("cost_exit_sl", self.cost_exit_sl),
            ("cost_exit_timeout", self.cost_exit_timeout),
            ("risk_per_trade", self.risk_per_trade),
            ("basis_stress", self.basis_stress),
        ):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {val}")
        if (
            not math.isfinite(self.min_leverage)
            or not math.isfinite(self.max_leverage)
            or self.min_leverage <= 0.0
            or self.max_leverage < self.min_leverage
        ):
            raise ValueError(
                f"Invalid leverage bounds: min_leverage={self.min_leverage}, max_leverage={self.max_leverage}"
            )


@njit
def _is_monotonic_non_decreasing(arr: np.ndarray) -> bool:
    for i in range(1, len(arr)):
        if arr[i] < arr[i - 1]:
            return False
    return True


@njit
def _funding_drag(
    fund_ts_ms: np.ndarray,
    fund_rates: np.ndarray,
    entry_ms: int,
    exit_ms: int,
    side: int,
) -> float:
    n_f = len(fund_ts_ms)
    if n_f == 0 or exit_ms <= entry_ms:
        return 0.0
    # Strict (entry_ms, exit_ms] window: funding settled at entry_ms does not apply to new entrant.
    i_start = np.searchsorted(fund_ts_ms, entry_ms, side="right")
    i_end = np.searchsorted(fund_ts_ms, exit_ms, side="right")
    drag = 0.0
    for k in range(i_start, i_end):
        drag += float(side) * fund_rates[k]
    return drag


@njit
def _simulate_futures_kernel(
    ts_1s: np.ndarray,
    high_1s: np.ndarray,
    low_1s: np.ndarray,
    close_1s: np.ndarray,
    fund_ts_ms: np.ndarray,
    fund_rates: np.ndarray,
    decision_ts_ms: np.ndarray,
    sides: np.ndarray,
    atr_15m_pct: np.ndarray,
    delay_entry_ms: np.ndarray,
    k_tp: float,
    k_sl: float,
    horizon_ms: int,
    cost_entry: float,
    cost_exit_tp: float,
    cost_exit_sl: float,
    cost_exit_timeout: float,
    risk_per_trade: float,
    min_leverage: float,
    max_leverage: float,
    basis_stress: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_ev = len(decision_ts_ms)
    n_bars = len(ts_1s)
    outcomes = np.full(n_ev, -1, dtype=np.int8)
    pnls = np.full(n_ev, np.nan, dtype=np.float64)
    exit_ts = np.full(n_ev, -1, dtype=np.int64)
    levs = np.zeros(n_ev, dtype=np.float64)

    if n_bars == 0 or n_ev == 0:
        return outcomes, pnls, exit_ts, levs

    for idx in range(n_ev):
        side = int(sides[idx])
        if side != 1 and side != -1:
            continue
        atr = atr_15m_pct[idx]
        if not np.isfinite(atr) or atr <= 0.0:
            continue
        sl_pct = k_sl * atr
        if sl_pct <= (cost_entry + cost_exit_sl):
            continue

        lev = risk_per_trade / sl_pct
        if lev < min_leverage:
            lev = min_leverage
        elif lev > max_leverage:
            lev = max_leverage

        entry_target_ms = decision_ts_ms[idx] + delay_entry_ms[idx]
        i0 = np.searchsorted(ts_1s, entry_target_ms)
        if i0 >= n_bars:
            continue

        ref_entry = close_1s[i0]
        if not np.isfinite(ref_entry) or ref_entry <= 0.0:
            continue
        p_entry = ref_entry * (1.0 + basis_stress) if side == 1 else ref_entry * (1.0 - basis_stress)
        if not np.isfinite(p_entry) or p_entry <= 0.0:
            continue

        tp_pct = k_tp * atr
        if side == 1:
            sl_px = p_entry * (1.0 - sl_pct)
            tp_px = p_entry * (1.0 + tp_pct)
        else:
            sl_px = p_entry * (1.0 + sl_pct)
            tp_px = p_entry * (1.0 - tp_pct)

        entry_actual_ms = ts_1s[i0]
        end_ms = entry_actual_ms + horizon_ms
        # Right-bound - 1 ensures we never inspect a bar strictly beyond entry_actual_ms + horizon_ms across gaps.
        i_end = np.searchsorted(ts_1s, end_ms, side="right") - 1
        if i_end < i0:
            i_end = i0

        exit_j = i_end
        outcome = OUTCOME_TIMEOUT
        r_price = 0.0
        exit_cost = cost_exit_timeout
        resolved = False

        for j in range(i0 + 1, i_end + 1):
            hi = high_1s[j]
            lo = low_1s[j]
            hit_sl = (lo <= sl_px) if side == 1 else (hi >= sl_px)
            if hit_sl:
                close_ret = ((close_1s[j] / p_entry) - 1.0) * float(side)
                sl_ret = -sl_pct
                r_price = close_ret if close_ret < sl_ret else sl_ret
                outcome = OUTCOME_SL
                exit_cost = cost_exit_sl
                exit_j = j
                resolved = True
                break

            hit_tp = (hi >= tp_px) if side == 1 else (lo <= tp_px)
            if hit_tp:
                r_price = tp_pct
                outcome = OUTCOME_TP
                exit_cost = cost_exit_tp
                exit_j = j
                resolved = True
                break

        if not resolved:
            r_price = ((close_1s[i_end] / p_entry) - 1.0) * float(side)

        exit_bar_ts = ts_1s[exit_j]
        f_drag = _funding_drag(fund_ts_ms, fund_rates, entry_actual_ms, exit_bar_ts, side)
        outcomes[idx] = outcome
        pnls[idx] = lev * (r_price - cost_entry - exit_cost - f_drag)
        exit_ts[idx] = exit_bar_ts
        levs[idx] = lev

    return outcomes, pnls, exit_ts, levs


def simulate_futures_events_1s(
    ts_1s: np.ndarray,
    high_1s: np.ndarray,
    low_1s: np.ndarray,
    close_1s: np.ndarray,
    fund_ts_ms: np.ndarray,
    fund_rates: np.ndarray,
    decision_ts_ms: np.ndarray,
    sides: np.ndarray,
    atr_15m_pct: np.ndarray,
    delay_entry_ms: np.ndarray,
    params: FuturesContractParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate continuous 1s ATR triple-barrier paths for perpetual futures events."""
    ts_arr = np.ascontiguousarray(ts_1s, dtype=np.int64)
    hi_arr = np.ascontiguousarray(high_1s, dtype=np.float64)
    lo_arr = np.ascontiguousarray(low_1s, dtype=np.float64)
    cl_arr = np.ascontiguousarray(close_1s, dtype=np.float64)
    if not (ts_arr.ndim == hi_arr.ndim == lo_arr.ndim == cl_arr.ndim == 1):
        raise ValueError("1s market arrays must be 1-dimensional")
    if not (len(ts_arr) == len(hi_arr) == len(lo_arr) == len(cl_arr)):
        raise ValueError("1s market arrays must have identical length")
    if len(ts_arr) > 1 and not _is_monotonic_non_decreasing(ts_arr):
        raise ValueError("ts_1s must be monotonic non-decreasing")

    ft_arr = np.ascontiguousarray(fund_ts_ms, dtype=np.int64)
    fr_arr = np.ascontiguousarray(fund_rates, dtype=np.float64)
    if not (ft_arr.ndim == fr_arr.ndim == 1):
        raise ValueError("Funding arrays must be 1-dimensional")
    if len(ft_arr) != len(fr_arr):
        raise ValueError("Funding arrays must have identical length")
    if len(ft_arr) > 1 and not _is_monotonic_non_decreasing(ft_arr):
        raise ValueError("fund_ts_ms must be monotonic non-decreasing")
    if len(fr_arr) > 0 and not np.all(np.isfinite(fr_arr)):
        raise ValueError("fund_rates must be finite")

    dec_arr = np.ascontiguousarray(decision_ts_ms, dtype=np.int64)
    side_arr = np.ascontiguousarray(sides, dtype=np.int8)
    atr_arr = np.ascontiguousarray(atr_15m_pct, dtype=np.float64)
    dent_arr = np.ascontiguousarray(delay_entry_ms, dtype=np.int64)
    if not (dec_arr.ndim == side_arr.ndim == atr_arr.ndim == dent_arr.ndim == 1):
        raise ValueError("Event arrays must be 1-dimensional")
    n_ev = len(dec_arr)
    if not (n_ev == len(side_arr) == len(atr_arr) == len(dent_arr)):
        raise ValueError("Event arrays must have identical length")
    if n_ev > 0:
        if np.any((side_arr != 1) & (side_arr != -1)):
            raise ValueError("sides must contain only +1 or -1")
        if np.any(dent_arr < 0):
            raise ValueError("delay_entry_ms must be non-negative")

    return _simulate_futures_kernel(
        ts_arr,
        hi_arr,
        lo_arr,
        cl_arr,
        ft_arr,
        fr_arr,
        dec_arr,
        side_arr,
        atr_arr,
        dent_arr,
        float(params.k_tp),
        float(params.k_sl),
        int(params.horizon_sec * 1000),
        float(params.cost_entry),
        float(params.cost_exit_tp),
        float(params.cost_exit_sl),
        float(params.cost_exit_timeout),
        float(params.risk_per_trade),
        float(params.min_leverage),
        float(params.max_leverage),
        float(params.basis_stress),
    )
