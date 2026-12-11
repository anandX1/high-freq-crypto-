# Phase 2a Perpetual Futures Falsification Plan (BTCUSDT 30m ATR Triple-Barrier)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test whether our verified 8-feature point-in-time + horizon-scaled CUSUM pipeline achieves positive out-of-sample risk-adjusted expectancy under real USD-M Perpetual Futures order-book fees (`8 / 14 / 20 bps`) using the cached 9-month `BTCUSDT` Parquet archive before building Phase 2b or live Testnet trading.

**Architecture:** Expose trailing `atr_15m_pct` as a point-in-time metadata column from `pit_features.py` / `cusum.py` (keeping `LOCKED_FEATURES` unchanged at 8 features), implement a Numba `@njit` ATR-scaled triple-barrier futures simulator (`futures_sim.py`) with directional maker/taker fees, 8h funding accrual, and `0.5%` fractional-risk sizing (`1x–5x`), and run a pre-registered Phase 2a CPCV/DSR/PBO evaluation script (`run_phase2a.py`) on months 1–9 only (`2025-12`–`2026-08`).

**Tech Stack:** Python `3.12` (`uv`), `polars`, `numpy`, `numba>=0.60.0` (`NUMBA_THREADING_LAYER=workqueue`), `lightgbm`, `scikit-learn`, `scipy`, `pytest`.

**Spec:** [2026-12-12-perp-futures-exchange-v2-design.md](file:///F:/moon%20tools/docs/superpowers/specs/2026-12-12-perp-futures-exchange-v2-design.md)

## Global Constraints

- Reuse existing `Gate1aConfig.default_12m_window` (`BTCUSDT`, `horizon_min=30`, `cusum_c=2.5`, months 1–9 only; months 10–12 strictly untouched).
- Keep all 52 existing Gate 1a tests passing with zero warnings (`uv run pytest -W error -v`).
- Keep `LOCKED_FEATURES` unchanged at the exact 8 features (`atr_15m_pct` is barrier/sizing metadata only, never fed into `X`).
- Pre-registered configs only: Config A (`k_tp=2.0, k_sl=1.0`) and Config B (`k_tp=1.5, k_sl=1.5`), counting every evaluated config in `N_trials` and `reports/trial_ledger.jsonl`.
- No live WebSocket/CCXT Testnet code in Phase 2a (gated behind `GO_TO_PHASE_2B`).

## Review Focus

1. **Zero/Sub-Fee ATR Skip (`sl_pct <= cost_rt`):** Flat `15m` segments where `k_sl * atr_15m_pct <= cost_entry + cost_exit_sl` must return `NO-TRADE` (`outcome = -1`, `pnl = nan`), never dividing by zero or trading below fee floor (pinned in Task 2).
2. **Same-Second SL-Before-TP Collision & Funding Boundary Semantics:** Simultaneous SL+TP touches inside one `1s` bar must settle `OUTCOME_SL`, and funding at `t_fund == entry_ts_ms` must NOT charge the entrant while `(entry_ts_ms, exit_ts_ms]` settlements apply exact `side * funding_rate` (pinned in Task 2).
3. **`atr_15m_pct` Point-in-Time Isolation & Backward Compatibility:** Exporting `atr_15m_pct` must remain invariant to future bars, avoid `NaN`/`inf`, and preserve the exact default 15-column schema of `sample_cusum_events(..., include_atr=False)` (pinned in Task 1).
4. **Gap Slippage Beyond `SL` & Notional Leverage Clamping:** When a 1s gap pierces `SL` cleanly past `-sl_pct`, realized return must reflect true `close_1s` gap slippage (not capped at `-risk_per_trade`), while `lev_notional` stays clamped in `[1.0, 5.0]` (pinned in Task 2).
5. **Holdout Lock & Full Trial Ledger Accounting:** `run_phase2a.py` must reject any month `>= holdout_start_ms` and log every evaluated config (`A`, `B`, compressed) into `reports/trial_ledger.jsonl` (pinned in Task 3).

---

### Task 1: Expose Point-in-Time `atr_15m_pct` Metadata Column

**Files:**
- Modify: `src/moon_copilot/features/pit_features.py:85-106,293-312`
- Modify: `src/moon_copilot/features/cusum.py:21-25,72-104`
- Test: `tests/test_features_and_cusum.py`

**Interfaces:**
- Consumes: Existing `atr_15m_pct` calculation inside `build_1m_feature_panel`.
- Produces:
  - `build_1m_feature_panel(...)` includes `"atr_15m_pct"` (`Float64`, `null` when price `<= 0` or warmup, never `NaN`/`inf`) in its returned DataFrame.
  - `sample_cusum_events(panel: pl.DataFrame, horizon_min: int = 30, cusum_c: float = 2.5, cooldown_min: int = 30, include_atr: bool = False) -> pl.DataFrame`.

- [ ] **Step 1: Write failing tests for `atr_15m_pct` export and `include_atr` flag**

Append to `tests/test_features_and_cusum.py`:
```python
def test_atr_15m_pct_metadata_export_and_opt_in_cusum_column():
    spot, fut, fund, met = _synthetic_market_tables(3000)
    panel = build_1m_feature_panel(spot, fut, fund, met)
    assert "atr_15m_pct" in panel.columns
    assert not bool(panel["atr_15m_pct"].is_nan().any())
    assert not bool(panel["atr_15m_pct"].is_infinite().any())

    ev_default = sample_cusum_events(panel, horizon_min=30, cusum_c=2.5, cooldown_min=30)
    assert "atr_15m_pct" not in ev_default.columns

    ev_with_atr = sample_cusum_events(
        panel, horizon_min=30, cusum_c=2.5, cooldown_min=30, include_atr=True
    )
    assert "atr_15m_pct" in ev_with_atr.columns
    assert ev_with_atr.height == ev_default.height
    assert (ev_with_atr["atr_15m_pct"].drop_nulls() > 0.0).all()
```

- [ ] **Step 2: Run failing test**

Run: `cmd /c "uv run pytest tests/test_features_and_cusum.py::test_atr_15m_pct_metadata_export_and_opt_in_cusum_column -v"`
Expected: FAIL (`AssertionError: assert 'atr_15m_pct' in panel.columns`).

- [ ] **Step 3: Update `src/moon_copilot/features/pit_features.py` and `src/moon_copilot/features/cusum.py`**

In `src/moon_copilot/features/pit_features.py`, include `"atr_15m_pct"` right after `"ref_close"` in `.select([...])`:
```python
    return merged.with_columns(
        pl.when(pl.col("sigma_short").is_finite() & pl.col("sigma_24h").is_finite())
        .then(pl.max_horizontal("sigma_short", "sigma_24h"))
        .otherwise(None)
        .cast(pl.Float64)
        .alias("sigma_safe"),
        pl.Series("leverage_star", lev_arr, dtype=pl.Int32),
        pl.col("close").cast(pl.Float64).alias("ref_close"),
    ).select(
        [
            "decision_ts_ms",
            "ref_close",
            "atr_15m_pct",
            "spot_ret_1m",
            "sigma_1m_24h",
            "sigma_short",
            "sigma_24h",
            "sigma_safe",
            "leverage_star",
            "rv_ratio_5m_60m",
            "atr_pct_rank_24h",
            "ema_slope_15m",
            "signed_vol_imb_5m",
            "volume_shock_5m",
            "perp_spot_basis_bps",
            "funding_rate_z30d",
            "oi_change_15m_pct",
        ]
    )
```

In `src/moon_copilot/features/cusum.py`, update `sample_cusum_events` signature and return schema:
```python
def sample_cusum_events(
    panel: pl.DataFrame,
    horizon_min: int = 30,
    cusum_c: float = 2.5,
    cooldown_min: int = 30,
    include_atr: bool = False,
) -> pl.DataFrame:
```
And in both the empty schema and final `.select(...)`:
```python
    base_cols = [
        "decision_ts_ms",
        "side",
        "leverage_star",
        "ref_close",
        "sigma_short",
        "sigma_24h",
        "sigma_safe",
    ]
    if include_atr:
        if "atr_15m_pct" not in ordered.columns:
            raise ValueError("include_atr=True requires 'atr_15m_pct' column in panel")
        base_cols.append("atr_15m_pct")
```
(Also adding `"atr_15m_pct": pl.Float64` to the empty `schema` dict when `include_atr=True`.)

- [ ] **Step 4: Run full test suite and commit**

Run: `cmd /c "uv run pytest -W error -v"`
Expected: PASS (`53 passed`).

Run: `cmd /c 'git add src/moon_copilot/features/pit_features.py src/moon_copilot/features/cusum.py tests/test_features_and_cusum.py && git commit -m "feat: expose point-in-time atr_15m_pct metadata for futures simulator"'`

---

### Task 2: Numba ATR Triple-Barrier Perpetual Futures Simulator (`futures_sim.py`)

**Files:**
- Create: `src/moon_copilot/sim/futures_sim.py`
- Test: `tests/test_futures_sim.py`

**Interfaces:**
- Produces:
  - `OUTCOME_SL = 0`, `OUTCOME_TIMEOUT = 1`, `OUTCOME_TP = 2` (aligned with `eval/model_runner.py` 3-class indices `0, 1, 2`).
  - `FuturesContractParams` dataclass (`k_tp: float = 2.0`, `k_sl: float = 1.0`, `horizon_sec: int = 1800`, `cost_entry: float = 0.0007`, `cost_exit_tp: float = 0.0007`, `cost_exit_sl: float = 0.0007`, `cost_exit_timeout: float = 0.0007`, `risk_per_trade: float = 0.005`, `min_leverage: float = 1.0`, `max_leverage: float = 5.0`, `basis_stress: float = 0.0`).
  - `simulate_futures_events_1s(ts_1s: np.ndarray, high_1s: np.ndarray, low_1s: np.ndarray, close_1s: np.ndarray, fund_ts_ms: np.ndarray, fund_rates: np.ndarray, decision_ts_ms: np.ndarray, sides: np.ndarray, atr_15m_pct: np.ndarray, delay_entry_ms: np.ndarray, params: FuturesContractParams) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]` returning `(outcomes, eq_pnls, exit_ts_ms, notional_leverages)`.

- [ ] **Step 1: Write failing tests covering SL-first tie, Long/Short symmetry, funding boundary `(t_entry, t_exit]`, sub-fee skip, gap slippage, and leverage clamp**

Create `tests/test_futures_sim.py`:
```python
import numpy as np
import pytest

from moon_copilot.sim.futures_sim import (
    OUTCOME_SL,
    OUTCOME_TIMEOUT,
    OUTCOME_TP,
    FuturesContractParams,
    simulate_futures_events_1s,
)


def _flat_1s(n_sec: int = 300, px: float = 100.0):
    ts = np.arange(n_sec, dtype=np.int64) * 1000
    h = np.full(n_sec, px, dtype=np.float64)
    l = np.full(n_sec, px, dtype=np.float64)
    c = np.full(n_sec, px, dtype=np.float64)
    return ts, h, l, c


@pytest.mark.parametrize("side", [1, -1])
def test_sl_first_collision_on_same_second_bar(side: int):
    ts, h, l, c = _flat_1s(200, 100.0)
    # ATR = 0.01 (1%), k_tp=2.0 (+2%), k_sl=1.0 (-1%). Both touched at t=10s -> MUST resolve SL
    h[10] = 103.0
    l[10] = 97.0
    params = FuturesContractParams(
        k_tp=2.0, k_sl=1.0, horizon_sec=100,
        cost_entry=0.0005, cost_exit_tp=0.0005, cost_exit_sl=0.0005, cost_exit_timeout=0.0005,
        risk_per_trade=0.005, min_leverage=1.0, max_leverage=5.0,
    )
    out, pnl, exit_ts, levs = simulate_futures_events_1s(
        ts, h, l, c,
        fund_ts_ms=np.empty(0, dtype=np.int64),
        fund_rates=np.empty(0, dtype=np.float64),
        decision_ts_ms=np.array([0], dtype=np.int64),
        sides=np.array([side], dtype=np.int8),
        atr_15m_pct=np.array([0.01], dtype=np.float64),
        delay_entry_ms=np.array([1000], dtype=np.int64),
        params=params,
    )
    # sl_pct = 0.01 -> lev = 0.005 / 0.01 = 0.5 clamped to min_leverage = 1.0
    assert out[0] == OUTCOME_SL
    assert levs[0] == pytest.approx(1.0)
    # Price SL loss = -0.01, total cost = 0.0010 -> -0.0110
    assert pnl[0] == pytest.approx(-0.011)
    assert exit_ts[0] == 10_000


def test_long_short_tp_sl_sizing_and_8h_funding_boundary():
    ts, h, l, c = _flat_1s(200, 100.0)
    # ATR = 0.002 (20 bps) -> sl_pct = 0.002 -> lev = 0.005 / 0.002 = 2.5x
    # Entry at t=1s (1000ms), Long TP = +40 bps (100.40) at t=50s, Short TP = -40 bps (99.60)
    h[50] = 100.45
    l[60] = 99.55
    # Funding at t=1000ms (== entry_ts_ms -> MUST NOT charge), t=20_000ms (inside -> MUST charge), t=55_000ms (after Long exit -> only Short!)
    fund_ts = np.array([1_000, 20_000, 55_000], dtype=np.int64)
    fund_rates = np.array([0.001, 0.0002, 0.0003], dtype=np.float64)

    params = FuturesContractParams(
        k_tp=2.0, k_sl=1.0, horizon_sec=100,
        cost_entry=0.0002, cost_exit_tp=0.0002, cost_exit_sl=0.0006, cost_exit_timeout=0.0006,
        risk_per_trade=0.005, min_leverage=1.0, max_leverage=5.0,
    )
    # Long hits TP at t=50s, pays only 20_000ms funding (+0.0002)
    out_l, pnl_l, exit_l, lev_l = simulate_futures_events_1s(
        ts, h, l, c, fund_ts, fund_rates,
        np.array([0], dtype=np.int64), np.array([1], dtype=np.int8),
        np.array([0.002], dtype=np.float64), np.array([1000], dtype=np.int64), params,
    )
    assert out_l[0] == OUTCOME_TP
    assert exit_l[0] == 50_000
    assert lev_l[0] == pytest.approx(2.5)
    # 2.5 * (0.004 - 0.0004 - 0.0002) = 2.5 * 0.0034 = 0.0085
    assert pnl_l[0] == pytest.approx(0.0085)

    # Short hits SL at t=50s (since h[50] = 100.45 > 100.20), pays 20_000ms funding CREDIT (-0.0002)
    out_s, pnl_s, exit_s, _ = simulate_futures_events_1s(
        ts, h, l, c, fund_ts, fund_rates,
        np.array([0], dtype=np.int64), np.array([-1], dtype=np.int8),
        np.array([0.002], dtype=np.float64), np.array([1000], dtype=np.int64), params,
    )
    assert out_s[0] == OUTCOME_SL
    assert exit_s[0] == 50_000
    # 2.5 * (-0.002 - 0.0008 - (-0.0002)) = 2.5 * -0.0026 = -0.0065
    assert pnl_s[0] == pytest.approx(-0.0065)


def test_sub_fee_atr_skip_and_gap_slippage_past_sl_and_timeout():
    ts, h, l, c = _flat_1s(200, 100.0)
    # Event 0: ATR = 0.0005 < 14 bps round-trip -> MUST skip (outcome=-1, nan)
    # Event 1: ATR = 0.002 -> SL = 99.80 (-20 bps), but bar t=10s gaps directly to close=99.00 (-100 bps)
    # Event 2: ATR = 0.01 -> neither SL nor TP hit, timeout at t=102s (close=100.50)
    h[10] = 99.50
    l[10] = 99.00
    c[10] = 99.00
    c[122] = 100.50

    params = FuturesContractParams(
        k_tp=2.0, k_sl=1.0, horizon_sec=100,
        cost_entry=0.0007, cost_exit_tp=0.0007, cost_exit_sl=0.0007, cost_exit_timeout=0.0007,
        risk_per_trade=0.005, min_leverage=1.0, max_leverage=5.0,
    )
    out, pnl, _, levs = simulate_futures_events_1s(
        ts, h, l, c,
        np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64),
        np.array([0, 0, 22_000], dtype=np.int64),
        np.array([1, 1, 1], dtype=np.int8),
        np.array([0.0005, 0.002, 0.01], dtype=np.float64),
        np.array([1000, 1000, 0], dtype=np.int64),
        params,
    )
    assert out[0] == -1 and np.isnan(pnl[0]) and levs[0] == 0.0
    # Gap through SL uses worse of SL (-0.002) and close (-0.010) -> -0.010; lev = 2.5
    assert out[1] == OUTCOME_SL
    assert pnl[1] == pytest.approx(2.5 * (-0.010 - 0.0014))
    assert out[2] == OUTCOME_TIMEOUT
    assert pnl[2] == pytest.approx(1.0 * (0.005 - 0.0014))
```

- [ ] **Step 2: Run failing tests**

Run: `cmd /c "uv run pytest tests/test_futures_sim.py -v"`
Expected: FAIL with `ModuleNotFoundError: No module named 'moon_copilot.sim.futures_sim'`.

- [ ] **Step 3: Implement `src/moon_copilot/sim/futures_sim.py`**

Create `src/moon_copilot/sim/futures_sim.py`:
```python
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numba import njit

OUTCOME_SL = 0
OUTCOME_TIMEOUT = 1
OUTCOME_TP = 2


@dataclass(frozen=True)
class FuturesContractParams:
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
        if self.k_tp <= 0.0 or not math.isfinite(self.k_tp):
            raise ValueError("k_tp must be finite and > 0")
        if self.k_sl <= 0.0 or not math.isfinite(self.k_sl):
            raise ValueError("k_sl must be finite and > 0")
        if self.horizon_sec <= 0:
            raise ValueError("horizon_sec must be > 0")
        for name, val in (
            ("cost_entry", self.cost_entry),
            ("cost_exit_tp", self.cost_exit_tp),
            ("cost_exit_sl", self.cost_exit_sl),
            ("cost_exit_timeout", self.cost_exit_timeout),
            ("risk_per_trade", self.risk_per_trade),
            ("basis_stress", self.basis_stress),
        ):
            if val < 0.0 or not math.isfinite(val):
                raise ValueError(f"{name} must be finite and >= 0")
        if self.min_leverage <= 0.0 or self.max_leverage < self.min_leverage:
            raise ValueError("Invalid leverage bounds")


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
    # Strict (entry_ms, exit_ms] window: funding settled at entry_ms does not apply to new entrant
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
        if not math.isfinite(atr) or atr <= 0.0:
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
        if not math.isfinite(ref_entry) or ref_entry <= 0.0:
            continue
        p_entry = ref_entry * (1.0 + basis_stress) if side == 1 else ref_entry * (1.0 - basis_stress)
        if p_entry <= 0.0:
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
        i_end = np.searchsorted(ts_1s, end_ms, side="right") - 1
        if i_end < i0:
            i_end = i0

        resolved = False
        for j in range(i0 + 1, i_end + 1):
            hi = high_1s[j]
            lo = low_1s[j]
            hit_sl = (lo <= sl_px) if side == 1 else (hi >= sl_px)
            if hit_sl:
                close_ret = ((close_1s[j] / p_entry) - 1.0) * float(side)
                sl_ret = -sl_pct
                r_price = close_ret if close_ret < sl_ret else sl_ret
                f_drag = _funding_drag(fund_ts_ms, fund_rates, entry_actual_ms, ts_1s[j], side)
                outcomes[idx] = OUTCOME_SL
                pnls[idx] = lev * (r_price - cost_entry - cost_exit_sl - f_drag)
                exit_ts[idx] = ts_1s[j]
                levs[idx] = lev
                resolved = True
                break

            hit_tp = (hi >= tp_px) if side == 1 else (lo <= tp_px)
            if hit_tp:
                f_drag = _funding_drag(fund_ts_ms, fund_rates, entry_actual_ms, ts_1s[j], side)
                outcomes[idx] = OUTCOME_TP
                pnls[idx] = lev * (tp_pct - cost_entry - cost_exit_tp - f_drag)
                exit_ts[idx] = ts_1s[j]
                levs[idx] = lev
                resolved = True
                break

        if not resolved:
            r_price = ((close_1s[i_end] / p_entry) - 1.0) * float(side)
            f_drag = _funding_drag(fund_ts_ms, fund_rates, entry_actual_ms, ts_1s[i_end], side)
            outcomes[idx] = OUTCOME_TIMEOUT
            pnls[idx] = lev * (r_price - cost_entry - cost_exit_timeout - f_drag)
            exit_ts[idx] = ts_1s[i_end]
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
    ts_arr = np.ascontiguousarray(ts_1s, dtype=np.int64)
    ft_arr = np.ascontiguousarray(fund_ts_ms, dtype=np.int64)
    if not _is_monotonic_non_decreasing(ts_arr):
        raise ValueError("ts_1s must be monotonic non-decreasing")
    if not _is_monotonic_non_decreasing(ft_arr):
        raise ValueError("fund_ts_ms must be monotonic non-decreasing")

    return _simulate_futures_kernel(
        ts_arr,
        np.ascontiguousarray(high_1s, dtype=np.float64),
        np.ascontiguousarray(low_1s, dtype=np.float64),
        np.ascontiguousarray(close_1s, dtype=np.float64),
        ft_arr,
        np.ascontiguousarray(fund_rates, dtype=np.float64),
        np.ascontiguousarray(decision_ts_ms, dtype=np.int64),
        np.ascontiguousarray(sides, dtype=np.int8),
        np.ascontiguousarray(atr_15m_pct, dtype=np.float64),
        np.ascontiguousarray(delay_entry_ms, dtype=np.int64),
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
```

- [ ] **Step 4: Run full test suite and commit**

Run: `cmd /c "uv run pytest -W error -v"`
Expected: PASS (`56+ passed`).

Run: `cmd /c 'git add src/moon_copilot/sim/futures_sim.py tests/test_futures_sim.py && git commit -m "feat: add Numba ATR triple-barrier perpetual futures simulator"'`

---

### Task 3: Phase 2a Pilot Runner (`run_phase2a.py`) & Synthetic E2E Test

**Files:**
- Create: `src/moon_copilot/run_phase2a.py`
- Test: `tests/test_phase2a_e2e.py`

**Interfaces:**
- Produces:
  - `evaluate_phase2a(cfg: Gate1aConfig, log_trials: bool = True) -> dict`
  - CLI entrypoint `python -m moon_copilot.run_phase2a --end-month 2026-11` evaluating Config A (`2.0/1.0`) and Config B (`1.5/1.5`) across `maker_limit_8bps`, `taker_base_14bps` (primary gate), `taker_stress_2s_14bps`, and `volatile_stress_20bps`, plus compressed subset (`atr_pct_rank_24h < 0.40`), computing DSR/PBO, logging every trial to `reports/trial_ledger.jsonl`, and writing `reports/phase2a_summary.md` with verdict `GO_TO_PHASE_2B` or `KILL_1M_FEATURES_NEED_ORDERBOOK`.

- [ ] **Step 1: Write failing E2E and holdout-lock tests (`tests/test_phase2a_e2e.py`)**

Create `tests/test_phase2a_e2e.py`:
```python
from pathlib import Path
import numpy as np
import polars as pl
import pytest

from moon_copilot.config import Gate1aConfig
from moon_copilot.run_phase2a import evaluate_phase2a


def _write_synthetic_5d_cache(cfg: Gate1aConfig) -> None:
    sym = cfg.symbol
    m = cfg.train_months[0]
    rng = np.random.default_rng(202)
    n_min = 5 * 1440
    start_ms = cfg.train_start_ms
    ts_1m = start_ms + np.arange(n_min, dtype=np.int64) * 60_000
    px_1m = 90_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.001, size=n_min)))
    vol_1m = rng.uniform(20.0, 200.0, size=n_min)

    spot_1m = pl.DataFrame({
        "ts_ms": ts_1m, "close_ts_ms": ts_1m + 59_999,
        "open": px_1m, "high": px_1m * 1.0015, "low": px_1m * 0.9985, "close": px_1m,
        "volume": vol_1m, "taker_buy_base_vol": vol_1m * 0.5,
    })
    fut_1m = spot_1m.with_columns((pl.col("close") * 1.0002).alias("close"))

    n_sec = n_min * 60
    ts_1s = start_ms + np.arange(n_sec, dtype=np.int64) * 1000
    px_1s = np.repeat(px_1m, 60) * np.exp(rng.normal(0.0, 0.0002, size=n_sec))
    spot_1s = pl.DataFrame({
        "ts_ms": ts_1s,
        "open": px_1s,
        "high": px_1s * 1.0004,
        "low": px_1s * 0.9996,
        "close": px_1s,
    })
    fund_ts = start_ms + np.arange(0, n_min, 480, dtype=np.int64) * 60_000
    funding = pl.DataFrame({"ts_ms": fund_ts, "funding_rate": np.full(len(fund_ts), 0.0001)})
    met_ts = start_ms + np.arange(0, n_min, 5, dtype=np.int64) * 60_000
    metrics = pl.DataFrame({
        "ts_ms": met_ts,
        "available_ts_ms": met_ts + 310_000,
        "sum_open_interest": np.full(len(met_ts), 80_000.0),
    })
    for sub, df in [("spot_1m", spot_1m), ("futures_1m", fut_1m), ("spot_1s", spot_1s), ("funding", funding), ("metrics", metrics)]:
        p = cfg.data_dir / sub / sym / f"{m}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(p)


def test_phase2a_end_to_end_pipeline_and_reports(tmp_path: Path):
    cfg = Gate1aConfig.default_12m_window(
        end_month="2026-11",
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
    )
    _write_synthetic_5d_cache(cfg)

    summary = evaluate_phase2a(cfg, log_trials=True)
    assert summary["verdict"] in {"GO_TO_PHASE_2B", "KILL_1M_FEATURES_NEED_ORDERBOOK"}
    assert summary["n_events"] > 0
    assert "dsr_across_scenarios" in summary
    assert "pbo_across_scenarios" in summary
    assert (cfg.reports_dir / "phase2a_summary.md").exists()
    assert (cfg.reports_dir / "trial_ledger.jsonl").exists()


def test_phase2a_rejects_holdout_month_leak(tmp_path: Path):
    cfg = Gate1aConfig.default_12m_window(
        end_month="2026-11",
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
    )
    _write_synthetic_5d_cache(cfg)
    leak_path = cfg.data_dir / "spot_1m" / cfg.symbol / f"{cfg.holdout_months[0]}.parquet"
    pl.read_parquet(cfg.data_dir / "spot_1m" / cfg.symbol / f"{cfg.train_months[0]}.parquet").write_parquet(leak_path)

    with pytest.raises(ValueError, match="Holdout lock violated"):
        evaluate_phase2a(cfg, log_trials=False)
```

- [ ] **Step 2: Run failing tests**

Run: `cmd /c "uv run pytest tests/test_phase2a_e2e.py -v"`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/moon_copilot/run_phase2a.py`**

Create `src/moon_copilot/run_phase2a.py`:
```python
from __future__ import annotations

import argparse
import numpy as np
import polars as pl

from moon_copilot.config import Gate1aConfig, LOCKED_FEATURES
from moon_copilot.eval.metrics import compute_pbo_from_matrix, deflated_sharpe_ratio
from moon_copilot.eval.model_runner import run_cpcv_lightgbm
from moon_copilot.eval.trial_ledger import append_trial_record
from moon_copilot.features.cusum import sample_cusum_events
from moon_copilot.features.pit_features import build_1m_feature_panel
from moon_copilot.run_gate1a import _compute_basis_stress_p95, _load_concat_parquet
from moon_copilot.sim.futures_sim import FuturesContractParams, simulate_futures_events_1s


def _build_phase2a_scenarios(horizon_sec: int, basis_stress_p95: float) -> list[tuple[str, FuturesContractParams, int]]:
    return [
        (
            "cfgA_2to1_maker_8bps_1s",
            FuturesContractParams(
                k_tp=2.0, k_sl=1.0, horizon_sec=horizon_sec,
                cost_entry=0.0002, cost_exit_tp=0.0002, cost_exit_sl=0.0006, cost_exit_timeout=0.0006,
                basis_stress=0.0,
            ),
            1000,
        ),
        (
            "cfgA_2to1_taker_14bps_1s",
            FuturesContractParams(
                k_tp=2.0, k_sl=1.0, horizon_sec=horizon_sec,
                cost_entry=0.0007, cost_exit_tp=0.0007, cost_exit_sl=0.0007, cost_exit_timeout=0.0007,
                basis_stress=0.0,
            ),
            1000,
        ),
        (
            "cfgA_2to1_taker_14bps_2s",
            FuturesContractParams(
                k_tp=2.0, k_sl=1.0, horizon_sec=horizon_sec,
                cost_entry=0.0007, cost_exit_tp=0.0007, cost_exit_sl=0.0007, cost_exit_timeout=0.0007,
                basis_stress=0.0,
            ),
            2000,
        ),
        (
            "cfgA_2to1_stress_20bps_1s",
            FuturesContractParams(
                k_tp=2.0, k_sl=1.0, horizon_sec=horizon_sec,
                cost_entry=0.0010, cost_exit_tp=0.0010, cost_exit_sl=0.0010, cost_exit_timeout=0.0010,
                basis_stress=0.0,
            ),
            1000,
        ),
        (
            "cfgA_2to1_taker_14bps_basis_stress",
            FuturesContractParams(
                k_tp=2.0, k_sl=1.0, horizon_sec=horizon_sec,
                cost_entry=0.0007, cost_exit_tp=0.0007, cost_exit_sl=0.0007, cost_exit_timeout=0.0007,
                basis_stress=basis_stress_p95,
            ),
            1000,
        ),
        (
            "cfgB_1to1_maker_8bps_1s",
            FuturesContractParams(
                k_tp=1.5, k_sl=1.5, horizon_sec=horizon_sec,
                cost_entry=0.0002, cost_exit_tp=0.0002, cost_exit_sl=0.0006, cost_exit_timeout=0.0006,
                basis_stress=0.0,
            ),
            1000,
        ),
        (
            "cfgB_1to1_taker_14bps_1s",
            FuturesContractParams(
                k_tp=1.5, k_sl=1.5, horizon_sec=horizon_sec,
                cost_entry=0.0007, cost_exit_tp=0.0007, cost_exit_sl=0.0007, cost_exit_timeout=0.0007,
                basis_stress=0.0,
            ),
            1000,
        ),
        (
            "cfgB_1to1_taker_14bps_2s",
            FuturesContractParams(
                k_tp=1.5, k_sl=1.5, horizon_sec=horizon_sec,
                cost_entry=0.0007, cost_exit_tp=0.0007, cost_exit_sl=0.0007, cost_exit_timeout=0.0007,
                basis_stress=0.0,
            ),
            2000,
        ),
    ]


def _passes_futures_gate(base_m: dict, lag_m: dict) -> bool:
    return bool(
        base_m["n_eff"] >= 1000.0
        and np.isfinite(base_m["brier_skill_score"]) and base_m["brier_skill_score"] > 0.0
        and np.isfinite(base_m["realized_ev_mean"]) and base_m["realized_ev_mean"] > 0.0
        and np.isfinite(base_m["bootstrap_p05_ev"]) and base_m["bootstrap_p05_ev"] > 0.0
        and np.isfinite(lag_m["realized_ev_mean"]) and lag_m["realized_ev_mean"] > 0.0
    )


def evaluate_phase2a(cfg: Gate1aConfig, log_trials: bool = True) -> dict:
    cfg.validate_holdout_lock(cfg.train_end_ms)
    spot_1m = _load_concat_parquet(cfg, "spot_1m")
    fut_1m = _load_concat_parquet(cfg, "futures_1m")
    spot_1s = _load_concat_parquet(cfg, "spot_1s")
    funding = _load_concat_parquet(cfg, "funding")
    metrics = _load_concat_parquet(cfg, "metrics")

    basis_stress_p95 = _compute_basis_stress_p95(spot_1m, fut_1m)
    panel = build_1m_feature_panel(
        spot_1m, fut_1m, funding, metrics,
        horizon_min=cfg.horizon_min,
        leverage_k=cfg.leverage_k,
        min_leverage=cfg.min_leverage,
        max_leverage=cfg.max_leverage,
        feed_latency_ms=cfg.feed_latency_ms,
        oi_max_stale_ms=cfg.oi_max_stale_ms,
    )
    events = sample_cusum_events(
        panel, horizon_min=cfg.horizon_min, cusum_c=cfg.cusum_c, cooldown_min=cfg.horizon_min, include_atr=True
    )

    ts_1s = spot_1s["ts_ms"].to_numpy()
    hi_1s = spot_1s["high"].to_numpy()
    lo_1s = spot_1s["low"].to_numpy()
    cl_1s = spot_1s["close"].to_numpy()
    fund_ts = funding["ts_ms"].to_numpy()
    fund_rates = funding["funding_rate"].to_numpy()

    dec_ts = events["decision_ts_ms"].to_numpy()
    sides = events["side"].to_numpy()
    atrs = events["atr_15m_pct"].to_numpy()
    X = events.select(list(LOCKED_FEATURES)).to_numpy()
    n_ev = len(dec_ts)
    embargo_ms = cfg.horizon_min * 60_000

    scenarios = _build_phase2a_scenarios(cfg.horizon_min * 60, basis_stress_p95)
    results: dict[str, dict] = {}
    sharpes: list[float] = []
    fold_sharpe_cols: list[np.ndarray] = []

    for sc_name, params, delay_ms in scenarios:
        delay_arr = np.full(n_ev, delay_ms, dtype=np.int64)
        outcomes, pnls, exit_ts, levs = simulate_futures_events_1s(
            ts_1s, hi_1s, lo_1s, cl_1s, fund_ts, fund_rates, dec_ts, sides, atrs, delay_arr, params
        )
        m = run_cpcv_lightgbm(X, outcomes, pnls, dec_ts + delay_arr, exit_ts, embargo_ms=embargo_ms)
        m["unfiltered_ev"] = float(np.nanmean(pnls)) if np.any(np.isfinite(pnls)) else float("nan")
        m["median_notional_lev"] = float(np.median(levs[levs > 0])) if np.any(levs > 0) else 0.0
        results[sc_name] = m
        sharpes.append(float(m["oos_sharpe"]))
        fold_sharpe_cols.append(m["fold_sharpes"])

    # Compression-gated subset on primary taker baseline (Config A)
    comp_mask = events["atr_pct_rank_24h"].fill_null(1.0).to_numpy() < 0.40
    if int(np.sum(comp_mask)) >= 60:
        d_c = np.full(int(np.sum(comp_mask)), 1000, dtype=np.int64)
        c_out, c_pnl, c_exit, c_lev = simulate_futures_events_1s(
            ts_1s, hi_1s, lo_1s, cl_1s, fund_ts, fund_rates,
            dec_ts[comp_mask], sides[comp_mask], atrs[comp_mask], d_c, scenarios[1][1],
        )
        cm = run_cpcv_lightgbm(X[comp_mask], c_out, c_pnl, dec_ts[comp_mask] + d_c, c_exit, embargo_ms=embargo_ms)
        cm["unfiltered_ev"] = float(np.nanmean(c_pnl)) if np.any(np.isfinite(c_pnl)) else float("nan")
        cm["median_notional_lev"] = float(np.median(c_lev[c_lev > 0])) if np.any(c_lev > 0) else 0.0
        results["cfgA_2to1_taker_14bps_1s_compressed"] = cm
        sharpes.append(float(cm["oos_sharpe"]))

    pass_a = _passes_futures_gate(results["cfgA_2to1_taker_14bps_1s"], results["cfgA_2to1_taker_14bps_2s"])
    pass_b = _passes_futures_gate(results["cfgB_1to1_taker_14bps_1s"], results["cfgB_1to1_taker_14bps_2s"])
    verdict = "GO_TO_PHASE_2B" if (pass_a or pass_b) else "KILL_1M_FEATURES_NEED_ORDERBOOK"

    min_folds = min(len(c) for c in fold_sharpe_cols) if fold_sharpe_cols else 0
    pbo_val = (
        compute_pbo_from_matrix(np.column_stack([c[:min_folds] for c in fold_sharpe_cols]))
        if min_folds >= 2 and len(fold_sharpe_cols) >= 2
        else 1.0
    )
    dsr_val = deflated_sharpe_ratio(np.asarray(sharpes), 1, max(3, int(results["cfgA_2to1_taker_14bps_1s"]["n_taken"])))

    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 2a Perpetual Futures Pilot Report (BTCUSDT 30m ATR Triple-Barrier)",
        "",
        f"- **Verdict:** `{verdict}`",
        f"- **CUSUM Events:** `{n_ev}` (`basis stress p95 = {basis_stress_p95 * 10_000:.2f} bps`)",
        f"- **DSR / PBO (across scenarios):** `DSR = {dsr_val:.3f}`, `PBO = {pbo_val:.3f}`",
        "",
        "| Scenario | N_eff | Med Lev | Taken | BSS | TP Recall | Realized EV | Boot p05 EV | Unfiltered EV |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sc_name, m in results.items():
        lines.append(
            f"| `{sc_name}` | {m['n_eff']:.1f} | {m['median_notional_lev']:.2f}x | {m['n_taken']} | "
            f"{m['brier_skill_score']:.4f} | {m['target_recall']:.3f} | {m['realized_ev_mean']:.5f} | "
            f"{m['bootstrap_p05_ev']:.5f} | {m['unfiltered_ev']:.5f} |"
        )
    (cfg.reports_dir / "phase2a_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if log_trials:
        for sc_key in ("cfgA_2to1_taker_14bps_1s", "cfgB_1to1_taker_14bps_1s"):
            m = results[sc_key]
            append_trial_record(
                cfg.reports_dir / "trial_ledger.jsonl",
                {
                    "trial_name": f"phase2a_{sc_key}",
                    "verdict": verdict,
                    "n_events": n_ev,
                    "n_eff": m["n_eff"],
                    "bss": m["brier_skill_score"],
                    "realized_ev_mean": m["realized_ev_mean"],
                    "bootstrap_p05_ev": m["bootstrap_p05_ev"],
                    "unfiltered_ev": m["unfiltered_ev"],
                },
            )
    return {
        "verdict": verdict,
        "n_events": n_ev,
        "dsr_across_scenarios": dsr_val,
        "pbo_across_scenarios": pbo_val,
        "scenarios": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2a BTCUSDT perpetual futures falsification pilot.")
    parser.add_argument("--end-month", default="2026-11")
    args = parser.parse_args()
    cfg = Gate1aConfig.default_12m_window(end_month=args.end_month)
    out = evaluate_phase2a(cfg)
    print(f"Phase 2a Verdict: {out['verdict']} (events={out['n_events']})")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run full test suite and commit**

Run: `cmd /c "uv run pytest -W error -v"`
Expected: ALL tests pass (`59+ passed`).

Run: `cmd /c 'git add src/moon_copilot/run_phase2a.py tests/test_phase2a_e2e.py && git commit -m "feat: add Phase 2a perpetual futures falsification runner and E2E tests"'`

---

### Task 4: Run Phase 2a Pilot on Cached 9-Month `BTCUSDT` Data

- [ ] **Step 1: Execute `run_phase2a` against `F:/moon tools/data`**

Run: `cmd /c "uv run python -m moon_copilot.run_phase2a --end-month 2026-11"`
Expected: Completes in <2 minutes using cached `BTCUSDT` `2025-12`–`2026-08` Parquets (zero holdout access), writes `reports/phase2a_summary.md` and appends Phase 2a trials to `reports/trial_ledger.jsonl`, printing `Phase 2a Verdict: GO_TO_PHASE_2B` or `KILL_1M_FEATURES_NEED_ORDERBOOK`.
