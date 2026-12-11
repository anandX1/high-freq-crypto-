# Crypto Directional Co-Pilot (V1) — Architecture & Falsification Design Spec

**Date:** 2026-12-12  
**Status:** Design Spec Pending User Review (Pre-Build Gate Active — no HUD, live recorder, or modeling code until approved; no live HUD/WebSocket build until Gate 0 and Gate 1 pass)  
**Target Workspace:** `F:/moon tools`  
**Target Environment:** Windows x86_64, `uv`-managed Python 3.12 virtual environment (CPU-first; local 4 GB GTX 1650 VRAM unused in V1)

---

## 1. Objective & Strategic Pivot

Build a manual-execution directional forecasting and risk-gating Co-Pilot for **`BTC`**, **`ETH`**, and **`SOL`** on **Moon.com**, governed by a strict **Gate 0 → Gate 1 → Gate 2 → Gate 3** falsification sequence.

### Why V1 Pivots Away from 30s–3m Exchange Micro-Scalping
Independent red-team audits and primary contract/data checks identified four hard incompatibilities in the initial 30s–3m micro-scalping design:
1. **Instrument Mismatch:** Moon.com is a house-banked, Anjouan-licensed directional barrier-betting venue, not an order-book exchange. Order-book queue simulators (`NautilusTrader`), L2 order-book imbalance, and bid-ask spread models simulate the wrong contract.
2. **Fee & Knockout Squeeze:** Moon.com charges a **1% opening fee on stake** (not notional), a **Performance Fee of ≥10% on realized profit**, dynamic holding fees for multi-hour positions (typically past ~8 hours), and enforces a path-dependent **Bust Price** (instant `-101%` stake loss on momentary touch). At low leverage, 1% of stake consumes tiny intraminute moves; at high leverage, routine noise triggers Bust.
3. **Human Reaction Latency:** Stacked signal confirmation plus human reading/clicking creates **2.5s–4.5s median lag (6s+ at p95)**, guaranteeing adverse selection on sub-second microstructure features.
4. **Compliance & Counterparty Boundary:** Moon.com Terms and Risk Disclosure prohibit automated play and exploiting delayed or erroneous prices, and permit voiding winning bets on erroneous/lagged quotes while keeping Bust losses. Feed-lag arbitrage is strictly banned.

**Locked V1 Direction:**
- **On Moon.com:** Focus exclusively on **5m–60m directional / volatility-expansion convexity forecasting** (`+100%` to `+300%` stake targets vs. `-100%` Bust with volatility-scaled leverage), where 3–6 seconds of human lag is small relative to the move.
- **Hard Fork Rule:** If **Gate 0** or **Gate 1** fails net positive expected value under Moon.com's exact contract and jurisdiction constraints, **stop Moon.com development immediately** and pivot the pipeline to an order-book crypto futures exchange with low/zero maker fees and API execution.

---

## 2. Venue Contract Specification & Math

All Gate 1 simulations and Gate 3 live EV checks must model Moon.com's **continuous-barrier settlement contract**:

### 2.1 Contract Parameters
- **Assets in Scope:** `BTC`, `ETH`, `SOL`. Platform-native RNG assets (`ORBT`, `TITN`) are permanently excluded on economic and compliance grounds.
- **Opening Fee ($f_{\text{open}}$):** `0.01` (1% of wagered stake).
- **Performance Fee ($f_{\text{perf}}$):** `≥ 0.10` (at least 10% of positive realized profit, verified against live UI/Fee Schedule in Gate 0).
- **Holding Fee ($f_{\text{hold}}(T)$):** Dynamic periodic charge if open past platform threshold (~8 hours); verified in Gate 0 for 5m–60m holds.
- **Settlement Drag ($d_{\text{close}}$):** Empirical adverse execution variance between displayed quote and actual settlement price, measured in Gate 0.
- **Bust Knockout:** Momentary touch of the Bust Price at any instant inside $[t_{\text{entry}}, t_{\text{entry}} + T]$ settles immediately at `-(1 + f_open) = -1.01` stake.

### 2.2 Payoff, Breakeven & Volatility-Scaled Leverage
For an asymmetric target $+G$ (fraction of stake, e.g., `1.00`, `2.00`, `3.00`) held against Bust (`-1.00`) and truncated at horizon $T$:
- **Target Hit Net PnL (before holding/drag):** $+ (1 - f_{\text{perf}}) G - f_{\text{open}} = +0.90G - 0.01$
- **Bust Net PnL:** $-1.00 - f_{\text{open}} = -1.01$
- **Time-Truncated Exit at $T$ (neither barrier hit):** Let $r_{\text{price}} = \pm (\text{price}_T / \text{price}_{\text{entry}} - 1)$ signed by trade direction, and gross mark-to-market stake return $r_T = L^* \cdot r_{\text{price}} - d_{\text{close}}$.
  - If $r_T > 0$: $\text{PnL}_T = (1 - f_{\text{perf}}) r_T - f_{\text{open}} - f_{\text{hold}}(T)$
  - If $r_T \le 0$: $\text{PnL}_T = \max(-1.00, r_T) - f_{\text{open}} - f_{\text{hold}}(T)$
- **Driftless Random-Walk Reference (for pure barrier hits before truncation):**
  - Breakeven win rate: $p^* = \frac{1.01}{0.90G + 1.00}$
  - Fair random-walk barrier probability: $p_0 = \frac{1}{1 + G}$
  - Expected random-walk stake PnL: $E[\text{PnL}_{\text{rw}}] = -\left(0.01 + 0.10 \cdot \frac{G}{1 + G}\right)$ (`-6.00%` at `+100%`, `-7.67%` at `+200%`, `-8.50%` at `+300%`).
- **Volatility-Scaled Leverage Rule ($L^*$):** Leverage is derived dynamically from current horizon volatility $\sigma_H$ so the Bust Price sits $k = 3.0$ standard deviations away (with pre-registered sensitivity checks at $k \in \{2.5, 3.5\}$):
  $$L^* = \text{clip}\left(\left\lfloor \frac{1}{k \cdot \sigma_H} \right\rfloor, 5, 100\right)$$
  The upper cap of `100x` prevents minor oracle/basis jitter from crossing Bust (`1.0%` distance), while the lower cap of `5x` guarantees `NO-TRADE` when $\sigma_H$ is too wide relative to expected payoff. If expected gross move at safe Bust distance cannot cover $\frac{f_{\text{open}}}{L^*}$ plus fees/drag, the setup emits `NO-TRADE`.

### 2.3 Jurisdiction & Tax Gate (India)
Gate 0 must confirm applicable Indian tax treatment (per-event non-offsetting 30% taxation under Section 115BBH vs. aggregate net winnings under Section 115BBJ / regulated accounting). If per-trade non-offsetting tax applies (e.g., at `+200%` target, breakeven jumps from `36.1%` to `~44.6%` before 1% TDS), post-tax EV is structurally negative and Moon.com is immediately killed at Gate 0.

---

## 3. Compliance & Security Red Lines

1. **Zero Automation:** Manual clicking by the user only. No DOM clickers, no headless browser scripts, no private endpoint scraping.
2. **No Browser Extension:** The V1 HUD (if Gate 1 passes) is strictly a standalone local web app bound to `127.0.0.1` with a local auth token and zero access to Moon.com's DOM.
3. **No Manual Quote Typing:** Entering Moon.com quotes into the HUD adds 4–8s of lag. Instead, the HUD renders the live reference price alongside a **maximum safe basis tolerance band** for instant visual confirmation.
4. **No Oracle-Lag Exploitation:** Cross-venue basis feeds are used solely as a **risk gate** (suppressing signals when basis exceeds safe tolerance relative to $1/L^*$), never to front-run delayed oracle ticks.

---

## 4. Lean V1 Architecture & Stack

### 4.1 Included vs. Deferred Tools

| Layer | V1 Specification | Deferred / Cut (Revisit Only After Gate 3 Ablation) |
| :--- | :--- | :--- |
| **Environment** | `uv`-managed Python 3.12 venv (`F:/moon tools/.venv`) | Multi-env Cython/Qlib setups; `--pre` pre-release wheels |
| **Gate 1 Data** | `data.binance.vision` (12 months `BTCUSDT`, `ETHUSDT`, `SOLUSDT`): Spot `1s` & `1m` klines, USD-M Futures `1m` klines, `fundingRate`, and `daily/metrics` (5m OI & ratios) | Raw multi-GB `aggTrades` downloads (unless required after Gate 1), paid L2 tick archives |
| **Gate 2+ Live Feed** | Native Python `asyncio` WebSockets (Binance, Bybit) + Pyth Hermes SSE; `ccxt` for REST backfill only | `NautilusTrader` 2.x, `Lean` |
| **Validation** | Batch `pandera` schema/integrity checks offline; lightweight inline assertions in live loop (monotonic `ts_recv_ns`, staleness, crossed quotes) | Per-tick `pandera` DataFrames, hard halts on single packet jitter |
| **Storage & Audit** | Immutable partitioned Parquet + `duckdb` (single-writer append / read-only readers) or SQLite WAL for concurrent HUD writes; Git commit + data manifest | `ArcticDB`, `QuestDB`, `ClickHouse`, `Druid`, `Pinot`, `TimescaleDB`, `Dolt` |
| **Modeling** | `LightGBM` (calibrated via rolling Beta or Platt scaling) with CUSUM event sampling / sample-uniqueness weights; monthly or drift-triggered offline refit | `Chronos-Bolt` (GPU/PyTorch), `Qlib`, Euclidean Dissimilarity Index, daily auto-swapping retrainer |
| **Offline Sweeps** | Vectorized NumPy / `vectorbt` (`numba>=0.60.0`, `NUMBA_THREADING_LAYER=workqueue`) with mandatory full trial logging | Unlogged hyperparameter grid mining |
| **Risk & HUD (Gate 3)** | Standalone `127.0.0.1` FastAPI + WebSocket HUD; 5th-percentile lower-bound EV gate; fractional Kelly capped by daily stake limit; CUSUM/Bayesian SPC kill-switch | Chrome Side Panel extension, fixed N-loss streak kill-switches |

### 4.2 Dataflow Pipeline

```mermaid
flowchart TD
    BV["Gate 1: Binance Vision 12-Month Archive (Final 3 Months Locked)"] --> NORM["Timestamp Unit Normalizer (Spot post-2025-01-01 us -> ms, Futures ms)"]
    NORM --> PAN["Offline Pandera Schema & Integrity Checks"]
    PAN --> FE["Point-in-Time Watermarked Feature Builder (8 Medium-Horizon Features)"]
    FE --> CUSUM["CUSUM / Volatility Event Sampler + Uniqueness Weights"]
    CUSUM --> SIM["Time-Truncated Continuous-Barrier Simulator (L*, Bust, 1% + >=10% Fees, Lognormal Lag)"]
    SIM --> CV["CPCV + LightGBM + Beta/Platt Calibration + Full Trial Log (DSR / PBO)"]
    CV -->|"Gate 1 PASS (5th-pct EV > 0 at p95 lag, DSR > 0.95, PBO < 0.20, 3m Holdout)"| G2["Gate 2: Asyncio WS Recorder + 50-Trial Human Reaction Benchmark"]
    CV -->|"Gate 1 FAIL"| FORK["Hard Fork: Pivot Pipeline to Real API Crypto Futures Exchange"]
    G2 -->|"PASS"| G3["Gate 3: Standalone 127.0.0.1 HUD + SQLite/DuckDB Audit + CUSUM Kill-Switch"]
```

---

## 5. Pre-Registered Gate 1 Edge Hypothesis & Feature Budget

Before writing Gate 1 modeling code, the following hypothesis is locked:

- **Inefficiency:** Volatility-compression breakout & leveraged-positioning cascade expansion across `5m`, `15m`, `30m`, and `60m` horizons on `BTCUSDT`, `ETHUSDT`, and `SOLUSDT`.
- **Economic Mechanism:** Extended low-volatility compression lowers realized $\sigma_H$, encouraging leveraged perpetual crowding (extreme funding and elevated open interest). Directional volume impulses breaking out of compression trigger forced short-covering / stop cascades and passive liquidity withdrawal, generating multi-minute positive tail skewness well matched to `+100%` to `+300%` convex targets.
- **Counterparty / Flow:** Over-leveraged perpetual traders stopped out or liquidated during regime transitions.
- **Expected Horizon & Latency Survival:** `15m`–`60m` structural repricing (with `5m` tested explicitly as the lower boundary); expected decay half-life is minutes rather than milliseconds, allowing survival across `p50 = 2.5s` / `p95 = 6.0s` human execution delay.
- **Locked 8-Feature Budget (Strictly Point-in-Time, Zero L2 OBI, Zero Chronos):**
  1. `rv_ratio_5m_60m`: 5m realized volatility divided by 60m realized volatility (from completed 1m Spot/Futures log returns).
  2. `atr_pct_rank_24h`: Percentile rank of 15m ATR / close over trailing 24h completed bars.
  3. `ema_slope_15m`: Normalized slope of 15m EMA(20) over trailing 3 completed 15m bars.
  4. `signed_vol_imb_5m`: `(2 * taker_buy_vol_5m - vol_5m) / vol_5m` from completed Futures 1m klines.
  5. `perp_spot_basis_bps`: `(futures_close - spot_close) / spot_close * 10000` at latest completed 1m bar.
  6. `funding_rate_z7d`: Trailing 7-day z-score of settled USD-M perpetual funding rate (available strictly post-settlement).
  7. `oi_change_15m_pct`: 15-minute percentage change in `sum_open_interest` from `futures/um/daily/metrics` (stamped at `create_time + 5m + 10s` availability margin to prevent interval-end leakage).
  8. `session_bucket`: Categorical UTC trading session index ∈ `{0, 1, 2, 3}` (6-hour UTC liquidity blocks: Asia, Europe/London, US/EU overlap, Late US).

---

## 6. Anti-Leakage, Statistical & Latency Protocol

1. **Timestamp Unit Normalization:** Binance Spot klines transitioned from milliseconds to **microseconds starting January 1, 2025**, whereas USD-M Futures retained milliseconds. Ingestion must explicitly detect and convert every timestamp to canonical UTC integer milliseconds (`ts_ms`) and validate monotonicity via Pandera batch tests.
2. **Point-in-Time Watermarks:** No feature at decision time $t_0$ may read any bar whose close timestamp exceeds $t_0 - \text{feed\_latency\_ms}$. All normalization/scaling transforms fit strictly within training folds.
3. **Anti-Overlap Sampling:** Never train or evaluate on a dense 1-second grid of overlapping 5m–60m labels. Trigger candidate events via **CUSUM / volatility-breakout filters** (or enforce López de Prado **sample-uniqueness weights**) and report **effective sample size ($N_{\text{eff}}$)**.
4. **Endogenous Latency & Conservative Collision Handling:**
   - Entry execution occurs at $t_{\text{entry}} = t_0 + \Delta$, sampling $\Delta$ from a right-skewed lognormal distribution (`p50 = 2.5s`, `p95 = 6.0s`, plus `10.0s` stress test and non-execution/requote penalty), evaluated across **Binance Spot `1s` klines** for intrabar continuous-barrier checks.
   - If a 1-second kline touches **both** Bust Price and Target $+G$ within the same 1s candle, resolve conservatively as **Bust first**.
5. **Multiple-Testing & Holdout Discipline:**
   - Reserve the **final 3 months** of the 12-month dataset as an untouched holdout (single final evaluation only).
   - Log **every** Gate 1 experiment (including failed horizons, thresholds, and leverage $k$ tests) in an append-only trial ledger.
   - Compute **Combinatorial Purged Cross-Validation (CPCV)**, **Deflated Sharpe Ratio (`DSR > 0.95`)**, and **Probability of Backtest Overfitting (`PBO < 0.20`)**.
   - Require the **5th-percentile lower confidence bound** of net EV (after `1%` open fee, `≥10%` profit fee, empirical closing drag, and `p95 = 6.0s` latency) to exceed `0` with $N_{\text{eff}} \ge 1,000$.

---

## 7. Phased Gate Execution Plan

### Gate 0 — Venue, Legal & Tax Verification (2 Days, Manual by User)
- **Deliverables:**
  1. Confirm Moon.com Terms §9.2 / Fee Schedule exact Performance Fee %, holding fee cadence/formula, and live Bust Price calculation on ticket UI.
  2. Confirm Indian tax classification (non-offsetting 30% per-trade vs. aggregate net winnings).
  3. Execute 10 demo trades (UI familiarity), then **15–20 minimum-stake real trades + 1 real withdrawal**. Record displayed entry quote, actual fill/settlement price, closing drag, and withdrawal processing time.
- **Blocking Verification Checklist (Record Before Gate 1 Sign-Off):**
  - Exact Performance Fee % (§9.2 / Fee Schedule)
  - Exact Holding Fee formula & start threshold (verify `0` for `5m–60m` holds)
  - Exact Bust Price formula verified on live ticket UI
  - Empirical closing settlement drag (`median` / `p95` bps across 15–20 real bets)
  - Oracle feed source & `median` / `p95` divergence vs. Binance & Pyth
  - Small real withdrawal completion time & status (§6.5)
  - India tax classification confirmed (offset vs. non-offsetting impact on EV)
- **Hard Kill:** Abort Moon.com if withdrawal is blocked/delayed, closing drag is erratic, or India tax rules render realistic win rates negative EV.

### Gate 1 — Historical Falsification Kill Test (3 Days, Built in `F:/moon tools`)
- **Deliverables:**
  1. `uv` Python 3.12 project with Binance Vision downloader + microsecond-safe normalizer + Pandera validation.
  2. Continuous time-truncated barrier simulator calibrated with Gate 0 parameters (or conservative baseline `f_open=0.01`, `f_perf=0.10` if run concurrently pending final Gate 0 decimals, re-run immediately with empirical Gate 0 drag before sign-off).
  3. Pre-registered LightGBM + Beta/Platt calibration + CUSUM sampling + CPCV + DSR/PBO report across `5m`, `15m`, `30m`, `60m` and `+100%`, `+200%`, `+300%` targets.
- **Hard Kill / Fork:** If no pre-registered horizon/target clears `5th-pct net EV > 0` at `p95 = 6.0s` latency, `DSR > 0.95`, `PBO < 0.20`, $N_{\text{eff}} \ge 1,000$, and the untouched 3-month holdout, **stop Moon.com development** and fork the research pipeline to a real crypto futures API exchange.

### Gate 2 — Live Basis & Reaction Calibration (5–7 Days, Conditional on Gate 1 Pass)
- **Deliverables:** Native `asyncio` Binance/Bybit + Pyth Hermes recorder using `ts_recv_ns` + 50-trial HUD reaction-time measurement tool. Re-run Gate 1 simulator with measured basis and empirical reaction latency.
- **Hard Kill:** Kill if measured basis divergence or p95 reaction lag turns net EV negative.

### Gate 3 — Standalone Shadow HUD → Tiny Live (2–4 Weeks, Conditional on Gate 2 Pass)
- **Deliverables:** Standalone `127.0.0.1` FastAPI + WebSocket HUD showing signal, TTL, reference mid, max safe basis band, target $+G$, volatility-scaled $L^*$, stake cap, and CUSUM SPC kill-switch; SQLite WAL / single-writer DuckDB audit log. Run `50–100` shadow signals for calibration/mechanics parity, then `200+` minimum-stake trades under a strict written daily stake cap before any scaling.
