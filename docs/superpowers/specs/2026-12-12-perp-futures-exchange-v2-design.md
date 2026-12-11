# Perpetual Futures Exchange Pivot (V2) — Falsification & Live Testnet Spec

**Date:** 2026-12-12  
**Status:** Design Spec Pending User Review (Pre-Build Gate Active — no live Testnet code until approved and Phase 2a + 2b pass)  
**Target Workspace:** `F:/moon tools`  
**Preceding Result:** [gate1a_summary.md](file:///F:/moon%20tools/reports/gate1a_summary.md) falsified Moon.com barrier bets (`KILL_OR_PIVOT_EXCHANGE`: `BSS = -0.0034`, `Target Recall = 0.000`, unfiltered EV `-11.01%` to `-13.35%`).

---

## 1. Objective & Scope

Evaluate whether our verified point-in-time `BTCUSDT` feature/CUSUM pipeline achieves positive out-of-sample risk-adjusted expectancy under **real USD-M Perpetual Futures order-book fees** (`Binance` / `Bybit`), and—only if validated across purged CPCV and the untouched 3-month holdout—deploy a **$0-risk live Testnet paper-trading runner** via `CCXT` + `asyncio`.

### Why Exchange Economics Change the Equation
- **Moon.com (Rejected in Gate 1a):** `1%` stake opening fee + `>=10%` profit fee + instant Bust knockouts + `p95 = 6.0s` human reaction lag.
- **Order-Book Perpetual Futures (Verified VIP 0 Schedules):**
  - **Binance USDS-M Futures VIP 0:** `0.020%` (`2.0 bps`) maker / `0.050%` (`5.0 bps`) taker (`1.8 / 4.5 bps` with BNB discount).
  - **Bybit Linear Perpetual VIP 0:** `0.020%` (`2.0 bps`) maker / `0.055%` (`5.5 bps`) taker.
  - **Programmatic API Execution:** Eliminates manual `2.5s–6.0s` human clicking lag (`<= 200 ms` colocated/typical REST+WS order placement; conservatively quantized to `1,000 ms` next-second bar in Phase 2a, stressed at `2,000 ms`).

---

## 2. Phase 2a Contract & Execution Simulator (`futures_sim.py`)

Phase 2a replaces Moon.com's barrier-betting simulator (`contract_sim.py` stays intact for Gate 1a reproducibility) with a Numba `@njit` **ATR-Scaled Triple-Barrier Perpetual Futures Simulator** using the already-cached 9-month `BTCUSDT` dataset (`2025-12`–`2026-08`, keeping `2026-09`–`2026-11` strictly untouched).

### 2.1 Pre-Registered Barrier Configurations (No Post-Hoc Barrier Mining)
Barriers are fixed at `decision_ts_ms` from trailing completed 15m ATR (`atr_15m_pct`, frozen point-in-time before entry):
- **Config A (Asymmetric 2:1 Trend/Breakout):** `TP = +2.0 * atr_15m_pct`, `SL = -1.0 * atr_15m_pct`, `max_hold = 30m` (`1800s`).
- **Config B (Symmetric 1:1 Control):** `TP = +1.5 * atr_15m_pct`, `SL = -1.5 * atr_15m_pct`, `max_hold = 30m` (`1800s`).
*(Both configs are counted explicitly in `N_trials` for Deflated Sharpe Ratio.)*

### 2.2 Cost, Funding & Collision Rules
- **Cost Scenarios (Round-Trip Notional Fraction):**
  1. **Maker-Entry + Taker-SL / Limit-TP (`8 bps`):** `2 bps` maker entry + `5 bps` taker exit / `0 bps` maker TP + `1 bps` adverse fill buffer (applied conservatively as `8 bps` flat round-trip on non-TP exits and `4 bps` on maker TP exits).
  2. **Full Taker Baseline Gate (`14 bps` — Primary Pass Gate):** `5 bps` taker fee per side (`10 bps`) + `2 bps` slippage per side (`4 bps`) = `0.0014` round-trip.
  3. **Volatile Breakout Stress (`20 bps`):** `0.0020` round-trip.
- **8-Hour Funding Accrual:** Any position whose interval `[t_entry_ms, t_exit_ms]` spans a recorded `fundingRate` timestamp `t_fund` adds `funding_drag += side * funding_rate` (so positive funding debits Longs and credits Shorts on notional; `funding` Parquet already cached for `2025-12`–`2026-08`).
- **Same-Second Collision Rule:** Any `1s` bar touching both `SL` and `TP` resolves conservatively as **`SL` first (`OUTCOME_SL = 0`)**.
- **Volatility-Targeted Sizing (No High-Leverage Bust Risk):** Using `atr_15m_pct` exported as a metadata column alongside `ref_close` from `pit_features.py` (never added as a 9th ML feature), risk `0.5%` (`r_risk = 0.005`) of account equity per `SL` distance:
  $$L_{\text{notional}} = \text{clip}\left(\frac{0.005}{\text{sl\_pct}}, 1.0, 5.0\right)$$
  Skip (`NO-TRADE`) if `sl_pct <= cost_rt` (stop distance smaller than round-trip fees). Equity return per trade $= L_{\text{notional}} \cdot (r_{\text{price}} - \text{cost\_rt} - \text{funding\_drag})$.

---

## 3. Pre-Registered Phase 2a Pipeline, Protocol & Pass/Kill Criteria

1. **Features & Sampling (Strict Control):** Reuse the exact 8 `LOCKED_FEATURES` from `pit_features.py` and horizon-scaled CUSUM (`c = 2.5`, `cooldown = 30m`) on cached `BTCUSDT` months `2025-12`–`2026-08`. This cleanly isolates whether switching venue economics alone unlocks edge before inventing new features.
2. **Model & Statistical Suite (Reuse `eval/`):**
   - 3-class `LightGBM` (`SL = 0`, `Time-Out = 1`, `TP = 2`) with fold-internal Platt calibration (`use_inner_cal`), `C(6,2) = 15`-path purged/embargoed CPCV, and fold-internal uniqueness weights (`N_eff`).
   - Fold-internal expected PnL gating: $\widehat{\text{EV}} = \sum_{c \in \{0,1,2\}} p_c \cdot \widehat{E}_{\text{fold}}[r_{\text{eq}} \mid y=c] > 0$, evaluated strictly on realized test-fold returns.
   - Compute `BSS`, `TP Recall`, Politis–Romano stationary block bootstrap **5th-percentile EV**, **DSR**, and **PBO**; append every trial to `reports/trial_ledger.jsonl`.
3. **Phase 2a Pass Threshold (Go to Phase 2b):**
   Under **Full Taker Baseline (`14 bps` round-trip + `1s` entry latency)** on at least one pre-registered config (`A` or `B`):
   - `N_eff >= 1,000`
   - `brier_skill_score > 0.0`
   - `realized_ev_mean > 0.0` **AND** `stationary_block_bootstrap_p05 > 0.0`
   - Confirmed under `2s` latency stress (`realized_ev_mean > 0.0`).
4. **Hard Kill / Pivot Rule:**
   If neither Config A nor Config B clears positive lower-bound EV under `14 bps` taker costs, **do NOT build a live Testnet bot around these `1m` features**. Report the exact empirical failure mode (`BSS <= 0` vs. fee erosion) and choose explicitly between: (a) researching sub-minute order-book microstructure (`aggTrades` + L2 depth) for `2 bps` maker execution, or (b) archiving the study.

---

## 4. Conditional Downstream Phases (Only If Phase 2a Passes)

### Phase 2b — Multi-Asset Futures `aggTrades` Proxy & Locked 3-Month Holdout (3–5 Days)
- Stream `BTCUSDT`, `ETHUSDT`, and `SOLUSDT` USD-M Futures `aggTrades` -> `1s` OHLC Parquet (verifying exact Futures intrabar fills rather than Spot `1s` proxy).
- Run pooled CPCV (`DSR > 0.95`, `PBO < 0.20`, per-asset breakdown) and perform the **single final evaluation** on the untouched holdout (`2026-09`–`2026-11`).

### Phase 3 — Live Binance / Bybit Testnet Paper-Trading Bot ($0 Real Risk)
- **Execution Adapter:** `asyncio` Binance/Bybit public WebSocket stream (`kline_1m`, `markPrice`, `openInterest`) + `ccxt.async_support` with `exchange.set_sandbox_mode(True)` (Bybit Testnet `BTC/USDT:USDT` or Binance Futures Testnet) using Testnet API keys only (fake USDT).
- **Parity & Safety Guards:**
  - Exact reuse of `build_1m_feature_panel` and trained `LightGBM` + Platt calibrator artifacts.
  - Hard risk controls: `max_open_positions = 1`, daily max drawdown kill-switch (`-2%` Testnet equity), feed staleness auto-pause (`> 5s`), and SQLite WAL / DuckDB trade & slippage audit log.
  - Validate **`200+` live Testnet paper trades** comparing realized Testnet slippage, fill latency, and calibration against Phase 2b backtest expectations before any mainnet consideration.
