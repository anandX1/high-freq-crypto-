# Crypto Directional Co-Pilot (V1) — Architecture & Falsification Design Spec

**Date:** 2026-12-12  
**Revision:** v1.1 (Reconciled Gemini + DeepSeek Red-Team Audit Fixes)  
**Status:** Gate 0 Approved to Start Manually; Gate 1 Ready Pending Final Spec Sign-Off (zero HUD or live WebSocket code until Gate 0 and Gate 1 pass)  
**Target Workspace:** `F:/moon tools`  
**Target Environment:** Windows x86_64, `uv`-managed Python 3.12 virtual environment (CPU-first; local 4 GB GTX 1650 VRAM unused in V1)

---

## 1. Objective & Strategic Pivot

Build a manual-execution directional forecasting and risk-gating Co-Pilot for **`BTC`**, **`ETH`**, and **`SOL`** on **Moon.com**, governed by a strict **Gate 0 → Gate 1a → Gate 1b → Gate 2 → Gate 3** falsification sequence.

### Why V1 Pivots Away from 30s–3m Exchange Micro-Scalping
Independent red-team audits and primary contract/data checks identified four hard incompatibilities in the initial 30s–3m micro-scalping design:
1. **Instrument Mismatch:** Moon.com is a house-banked, Anjouan-licensed directional barrier-betting venue, not an order-book exchange. Order-book queue simulators (`NautilusTrader`), L2 order-book imbalance, and bid-ask spread models simulate the wrong contract.
2. **Fee & Knockout Squeeze:** Moon.com charges a **1% opening fee on stake** (not notional), a **Performance Fee of ≥10% on realized profit** (10% is the floor, not conservative), dynamic holding fees for multi-hour positions (typically past ~8 hours), and enforces a path-dependent **Bust Price** (instant stake knockout on momentary touch). At low leverage, 1% of stake consumes tiny intraminute moves; at high leverage, routine noise triggers Bust.
3. **Human Reaction Latency:** Stacked signal confirmation plus human reading/clicking creates **2.5s–4.5s median lag (6s+ at p95)**, guaranteeing adverse selection on sub-second microstructure features.
4. **Compliance & Counterparty Boundary:** Moon.com Terms and Risk Disclosure prohibit automated play and exploiting delayed or erroneous prices, and permit voiding winning bets on erroneous/lagged quotes while keeping Bust losses. Feed-lag arbitrage is strictly banned.

**Locked V1 Direction:**
- **On Moon.com:** Focus exclusively on **5m–60m directional / volatility-expansion convexity forecasting** (`+100%` to `+300%` stake targets vs. `-100%` Bust with volatility-scaled leverage), where 3–6 seconds of human lag is small relative to the move.
- **Hard Fork Rule:** If **Gate 0** or **Gate 1** fails net positive expected value under Moon.com's exact contract and jurisdiction constraints, **stop Moon.com development immediately** and pivot the pipeline to an order-book crypto futures exchange with low/zero maker fees and API execution.

---

## 2. Venue Contract Specification & Math

All Gate 1 simulations and Gate 3 live EV checks must model Moon.com's **continuous-barrier, time-truncated settlement contract**:

### 2.1 Contract Parameters & Cash-Flow Variants
- **Assets in Scope:** `BTC`, `ETH`, `SOL`. Platform-native RNG assets (`ORBT`, `TITN`) are permanently excluded on economic and compliance grounds.
- **Opening Fee ($f_{\text{open}}$):** `0.01` (1% of wagered stake). Gate 0 must verify exact wallet cash flows between:
  - *Variant A (Additive Fee):* Total debit `1.01` (`1.00` active stake + `0.01` fee); Bust returns `0` (`-1.01` net).
  - *Variant B (Deducted-from-Stake):* Total debit `1.00` (`0.99` active stake + `0.01` fee); Bust returns `0` (`-1.00` net, scaling gains off `0.99`).
  Gate 1 uses the Gate 0 verified formula (defaulting to Variant A and stressing both until verified).
- **Performance Fee ($f_{\text{perf}}$):** `0.10` is the **best-case floor** (minimum 10% on positive realized profit). Gate 0 verifies the live UI rate and whether it applies to gross profit or profit net of $f_{\text{open}}$. Gate 1 stresses `f_perf ∈ {0.10, 0.15, 0.20}`.
- **Holding Fee ($f_{\text{hold}}(T)$):** Dynamic periodic charge if open past platform threshold (~8 hours); verified in Gate 0 for 5m–60m holds.
- **Settlement Drag ($d_{\text{price}}$):** Empirical adverse execution variance measured in **price decimal** (`bps / 10_000`) between displayed quote and actual settlement price in Gate 0, applied **inside leverage $L^*$**.
- **Target Execution Mode (Auto-TP vs. Manual Close):** Gate 0 must confirm whether Moon.com provides server-side automatic Take-Profit / limit closes at $+G$.
  - *If Auto-TP exists:* $+G$ triggers instantaneously on barrier touch (minus any Gate 0 closing drag $d_{\text{price}}$ inside $L^*$).
  - *If Manual Close only:* Reaching $+G$ triggers a simulated exit delay $\Delta_{\text{exit}}$ drawn from the human latency distribution (`p50 = 2.5s`, `p95 = 6.0s`) plus $d_{\text{price}}$ inside $L^*$, checking whether Bust occurs during $\Delta_{\text{exit}}$. Until Gate 0 confirms, Gate 1 reports **both** Auto-TP and Manual-Exit results.
- **Bust Knockout:** Momentary touch of the Bust Price at any instant inside $[t_{\text{entry}}, t_{\text{exit}}]$ settles immediately as a total loss (`-1.01` under Variant A).

### 2.2 Payoff, Breakeven & Volatility-Scaled Leverage
For an asymmetric target $+G$ (fraction of stake, e.g., `1.00`, `2.00`, `3.00`) held against Bust (`-1.00`) and truncated at horizon $T$:
- **Target Hit Gross Stake Return:**
  - Under Auto-TP: $r_{\text{win}} = G - L^* \cdot d_{\text{price}}$
  - Under Manual Close: $r_{\text{win}} = L^* \cdot (r_{\text{exit}} - d_{\text{price}})$ measured at $t_{\text{trigger}} + \Delta_{\text{exit}}$ (or `-1.00` if Bust is touched during exit delay).
  - Net Target PnL (Variant A): $\text{PnL}_{\text{target}} = (1 - f_{\text{perf}}) \max(r_{\text{win}}, 0) + \min(r_{\text{win}}, 0) - f_{\text{open}} - f_{\text{hold}}(T)$.
- **Bust Net PnL (Variant A):** $\text{PnL}_{\text{bust}} = -1.00 - f_{\text{open}} = -1.01$.
- **Time-Truncated Exit at $T$ (neither barrier hit):** Let $r_{\text{price}} = \pm (\text{price}_T / \text{price}_{\text{entry}} - 1)$ signed by trade direction. Gross mark-to-market stake return is:
  $$r_T = L^* \cdot (r_{\text{price}} - d_{\text{price}})$$
  - If $r_T > 0$: $\text{PnL}_{\text{timeout}} = (1 - f_{\text{perf}}) r_T - f_{\text{open}} - f_{\text{hold}}(T)$
  - If $r_T \le 0$: $\text{PnL}_{\text{timeout}} = \max(-1.00, r_T) - f_{\text{open}} - f_{\text{hold}}(T)$
- **Driftless Random-Walk Reference (pure Auto-TP barrier hits before truncation, $f_{\text{perf}} = 0.10$, $d_{\text{price}} = 0$):**
  - Breakeven win rate: $p^* = \frac{1.01}{0.90G + 1.00}$
  - Fair random-walk barrier probability: $p_0 = \frac{1}{1 + G}$
  - Expected random-walk stake PnL: $E[\text{PnL}_{\text{rw}}] = -\left(0.01 + 0.10 \cdot \frac{G}{1 + G}\right)$ (`-6.00%` at `+100%`, `-7.67%` at `+200%`, `-8.50%` at `+300%`).
- **Volatility-Scaled Leverage Rule ($L^*$ — No Clip-Up, Breakout-Safe):**
  To avoid over-leveraging during volatility compression or violating risk limits during high volatility, define $\sigma_{\text{safe}}$ identically in backtest and live:
  - $\sigma_H^{\text{short}}$: realized volatility from completed trailing 1m log returns over $\max(60\text{m}, 2H)$, scaled by $\sqrt{H}$.
  - $\sigma_H^{\text{24h}}$: realized volatility from completed trailing 24h 1m log returns, scaled by $\sqrt{H}$.
  - $\sigma_{\text{safe}} = \max(\sigma_H^{\text{short}}, \sigma_H^{\text{24h}})$.
  - Raw leverage with primary $k = 3.0$ ($k \in \{2.5, 3.5\}$ used strictly as post-hoc sensitivity checks, never selectable):
    $$L_{\text{raw}} = \left\lfloor \frac{1}{k \cdot \sigma_{\text{safe}}} \right\rfloor$$
  - **Hard Gate (never clip up from below):**
    - If $L_{\text{raw}} < 5 \implies$ emit **`NO-TRADE`** immediately.
    - Else $L^* = \min(L_{\text{raw}}, 100)$.
    - If expected gross move at safe Bust distance cannot cover $\frac{f_{\text{open}}}{L^*}$ plus fees and $d_{\text{price}}$, emit **`NO-TRADE`**.

### 2.3 Jurisdiction & Tax Sensitivity (India)
Gate 0 must obtain clear tax classification between online gaming net-winnings treatment (**Section 115BBJ**) and non-offsetting VDA transfer treatment (**Section 115BBH / 194S TDS** — note Moon.com operates as an Anjouan gaming product, so 194S TDS may not apply). Gate 1 reports post-tax EV sensitivity across three tax regimes: **`0%` (pre-tax)**, **`30%` on net portfolio winnings**, and **`30%` per winning bet with zero loss offset** (which pushes $+200\%$ target breakeven from `36.1%` to `~44.6%`). Do not hard-kill on an unverified tax assumption; settle tax treatment in Gate 0 before risking meaningful capital.

---

## 3. Compliance & Security Red Lines

1. **Zero Automation:** Manual clicking by the user only. No DOM clickers, no headless browser scripts, no private endpoint scraping.
2. **No Browser Extension:** The V1 HUD (Gate 3) is strictly a standalone local web app bound to `127.0.0.1` with a local auth token and zero DOM access to Moon.com.
3. **No Manual Quote Typing:** Entering Moon.com quotes into the HUD adds 4–8s of lag. Instead, the HUD renders the live reference price alongside a **maximum safe basis tolerance band** for visual confirmation.
4. **Public Basis Features vs. Prohibited Oracle-Lag Exploitation:** Public Binance/Bybit perpetual-spot basis and funding rates are standard market features (`perp_spot_basis_bps`). The compliance red line strictly forbids exploiting stale or erroneous Moon.com oracle quotes; cross-venue/oracle basis monitoring in Gate 2–3 is used solely to suppress trades when basis risk exceeds tolerance relative to $1/L^*$.

---

## 4. Lean V1 Architecture & Stack

### 4.1 Included vs. Deferred Tools

| Layer | V1 Specification | Deferred / Cut (Revisit Only After Gate 3 Ablation) |
| :--- | :--- | :--- |
| **Environment** | `uv`-managed Python 3.12 venv (`F:/moon tools/.venv`) | Multi-env Cython/Qlib setups; `--pre` pre-release wheels |
| **Gate 1 Historical Data** | `data.binance.vision` (12 months `BTCUSDT`, `ETHUSDT`, `SOLUSDT`): Spot `1s` & `1m` klines, USD-M Futures `1m` klines, `fundingRate`, `daily/metrics` (5m OI & ratios), and `futures/um` `aggTrades` streamed directly to `1s` Futures OHLC Parquet | Keeping raw multi-GB CSV/ZIP files on disk; paid L2 tick archives |
| **Gate 2+ Live Feed** | Native Python `asyncio` WebSockets (Binance, Bybit) + Pyth Hermes SSE; `ccxt` for REST backfill only | `NautilusTrader` 2.x, `Lean` |
| **Validation & ETL** | `polars` + `duckdb` for streaming Parquet partition processing; batch `pandera` schema/integrity checks offline; lightweight inline assertions live | `vectorbt`, `numba`, per-tick `pandera` DataFrames, hard halts on single packet jitter |
| **Storage & Audit** | Immutable partitioned Parquet + `duckdb` (single-writer append / read-only readers) or SQLite WAL for concurrent HUD writes; Git commit + data manifest | `ArcticDB`, `QuestDB`, `ClickHouse`, `Druid`, `Pinot`, `TimescaleDB`, `Dolt` |
| **Modeling & EV** | `LightGBM` **3-class classifier** (`Bust`, `Time-Out`, `Target`) with CUSUM signed event sampling + rolling Platt/Dirichlet calibration + fold-internal $\widehat{E}[\text{PnL}_{\text{timeout}}]$ + stationary block bootstrap lower-bound EV | `Chronos-Bolt`, `Qlib`, Euclidean Dissimilarity Index, daily auto-swapping retrainer, binary-EV approximations |
| **Risk & HUD (Gate 3)** | Standalone `127.0.0.1` FastAPI + WebSocket HUD; 5th-percentile lower-bound EV gate; fractional Kelly capped by daily stake limit; CUSUM/Bayesian SPC kill-switch | Chrome Side Panel extension, fixed N-loss streak kill-switches |

### 4.2 Dataflow Pipeline

```mermaid
flowchart TD
    BV["Gate 1: Binance Vision 12-Month Archive (Final 3 Months Locked)"] --> STREAM["Stream Spot 1s + Futures aggTrades Zips -> 1s Parquet (Drop Raw CSV/ZIP)"]
    STREAM --> NORM["Timestamp Normalizer (Spot post-2025-01-01 us -> ms; Metrics Gap FFill <= 30m)"]
    NORM --> PAN["Offline Pandera Schema & Integrity Checks"]
    PAN --> FE["Point-in-Time Watermarked Feature Builder (8 Hypothesis-Aligned Features)"]
    FE --> CUSUM["Signed Volatility-Normalized CUSUM Sampler (Long / Short Triggers) + Uniqueness Weights"]
    CUSUM --> SIM["Dual-Proxy 1s Barrier Simulator (Spot 1s & Futures 1s; L* No-Clip-Up, Fees, Lognormal Lag)"]
    SIM --> CV["CPCV + 3-Class LightGBM + Calibration + Stationary Block Bootstrap EV + Full Trial Log (DSR / PBO)"]
    CV -->|"Gate 1a + 1b PASS"| G2["Gate 2: Asyncio WS Recorder + 50-Trial Human Reaction Benchmark"]
    CV -->|"Gate 1a/1b FAIL"| FORK["Hard Fork: Pivot Pipeline to Real API Crypto Futures Exchange"]
    G2 -->|"PASS"| G3["Gate 3: Standalone 127.0.0.1 HUD + SQLite/DuckDB Audit + CUSUM Kill-Switch"]
```

---

## 5. Pre-Registered Gate 1 Hypothesis, Direction & 8-Feature Budget

Before running any Gate 1 model, the following specification is locked:

- **Inefficiency:** Volatility-compression breakout & leveraged-positioning cascade expansion across `BTCUSDT`, `ETHUSDT`, and `SOLUSDT`.
- **Economic Mechanism:** Extended low-volatility compression encourages crowded leveraged perpetual positioning (elevated 30d funding z-scores and rising open interest). When a high-volume directional breakout impulse triggers, forced stop-outs and liquidations generate sustained multi-minute tail continuation suited to `+100%` to `+300%` convex barrier targets.
- **Candidate Direction & CUSUM Sampler Specification:**
  - Computed on completed 1m Spot log returns $r_t$ with trailing volatility $\sigma_{\text{24h}, 1\text{m}}$:
    - $S_t^+ = \max(0, S_{t-1}^+ + r_t)$, $S_t^- = \min(0, S_{t-1}^- + r_t)$
    - Primary threshold $h_t = c \cdot \sigma_{\text{24h}, 1\text{m}}$ with $c = 2.5$ (logged sensitivity check at $c \in \{2.0, 3.0\}$).
    - When $S_t^+ \ge h_t$: emit candidate **`LONG`** (`side = +1`) and reset $S_t^+ = 0$.
    - When $S_t^- \le -h_t$: emit candidate **`SHORT`** (`side = -1`) and reset $S_t^- = 0$.
- **Locked 8-Feature Budget (All Aligned with Volume-Impulse Hypothesis, Strictly Point-in-Time):**
  1. `rv_ratio_5m_60m`: 5m realized volatility divided by 60m realized volatility (from completed 1m bars).
  2. `atr_pct_rank_24h`: Percentile rank of 15m ATR / close over trailing 24h completed bars.
  3. `ema_slope_15m_aligned`: `side * ema_slope_15m` (directional trend alignment over trailing 3 completed 15m bars).
  4. `signed_vol_imb_5m_aligned`: `side * (2 * taker_buy_vol_5m - vol_5m) / vol_5m` from completed Futures 1m klines.
  5. `volume_shock_5m`: 5-minute total Futures volume z-score relative to trailing 30-day 5m volume distribution (captures breakout flow magnitude).
  6. `perp_spot_basis_bps_aligned`: `side * (futures_close - spot_close) / spot_close * 10000` at latest completed 1m bar.
  7. `funding_rate_z30d_aligned`: `side * zscore_30d(funding_rate)` over trailing 30 days (**90 settlements** at 8h cadence, stamped strictly post-settlement).
  8. `oi_change_15m_pct`: 15-minute percentage change in `sum_open_interest` from `futures/um/daily/metrics` (stamped at `create_time + 5m + 10s` availability margin; missing daily metrics files forward-filled up to `30m` max staleness before marking invalid).
  *(When pooling BTC, ETH, and SOL in Gate 1b, include `asset_id` categorical indicator only as the pooled series identifier.)*

### 3-Class Meta-Labeling & Net EV Formula
LightGBM predicts calibrated probabilities over the three contract outcomes `(Bust, Time-Out, Target)` on signed CUSUM triggers:
$$\widehat{\text{EV}} = p_{\text{target}} \cdot \text{PnL}_{\text{target}} + p_{\text{bust}} \cdot \text{PnL}_{\text{bust}} + p_{\text{timeout}} \cdot \widehat{E}_{\text{fold}}[\text{PnL}_{\text{timeout}}]$$
where $\widehat{E}_{\text{fold}}[\text{PnL}_{\text{timeout}}]$ is estimated strictly inside the training folds (never leaked from test folds). Trades fire only when the **5th-percentile stationary block bootstrap lower bound** of net EV exceeds `0`.

---

## 6. Anti-Leakage, Dual-Proxy & Statistical Protocol

1. **Streaming Ingestion & Timestamp Normalization:**
   - Stream `1s` Spot ZIPs and `aggTrades` Futures ZIPs directly into compressed daily/monthly Parquet keeping `[ts_ms, open, high, low, close]` and delete raw ZIP/CSV files immediately.
   - Normalize post-`2025-01-01` Binance Spot **microsecond** timestamps (`ts_us -> ts_ms`) alongside Futures **millisecond** timestamps; verify monotonic UTC `ts_ms` via offline Pandera partition checks.
2. **Dual Intrabar Barrier Proxies:** Because Moon.com's exact oracle (Pyth / dxFeed / composite) is identified in Gate 0 and `futures/um` `1s` klines do not exist on Binance Vision, Gate 1 evaluates every event across **both** Spot `1s` Parquet and Futures `aggTrades`-built `1s` Parquet, reporting the **worst-case** net EV across the two proxies.
3. **Point-in-Time Watermarks & Anti-Overlap:**
   - No feature at $t_0$ may read any bar closing after $t_0 - \text{feed\_latency\_ms}$. All scalers and calibrators fit strictly inside training folds.
   - CUSUM sampling plus López de Prado sample-uniqueness weights prevent overlapping-label inflation; report **effective sample size ($N_{\text{eff}}$)** explicitly.
4. **Endogenous Latency & Conservative Ties:**
   - Entry executes at $t_{\text{entry}} = t_0 + \Delta_{\text{entry}}$, sampled from a right-skewed lognormal distribution (`p50 = 2.5s`, `p95 = 6.0s`, plus `10.0s` stress test and requote/non-execution penalty).
   - If Manual Close applies (no Auto-TP), exit executes at $t_{\text{trigger}} + \Delta_{\text{exit}}$ with the same latency distribution.
   - Any 1s bar touching both Bust and $+G$ resolves conservatively as **Bust first**.
5. **Multiple-Testing, Power & Holdout Discipline:**
   - Lock the **final 3 months** of the 12-month dataset untouched until final evaluation (single look only); report holdout $N_{\text{eff}}$ separately.
   - Require **$N_{\text{eff}} \ge 200$ per horizon** and **$N_{\text{eff}} \ge 1,000$ pooled** across train/CV.
   - Log every tested configuration (`horizon × target × proxy × fee/tax stress`) in an append-only trial ledger; compute **CPCV**, **Deflated Sharpe Ratio (`DSR > 0.95`)**, **Probability of Backtest Overfitting (`PBO < 0.20`)**, and **stationary block bootstrap 5th-percentile net EV**.

---

## 7. Phased Gate Execution Plan

### Gate 0 — Venue, Legal & Tax Verification (2–5 Calendar Days, Manual by User, Approved to Start Now)
- **Deliverables:**
  1. Confirm Moon.com Terms §9.2 / Fee Schedule exact Performance Fee %, fee-base cash flow (Variant A vs. Variant B, gross vs. net profit), holding fee threshold, live Bust Price formula, and whether server-side **Auto Take-Profit** exists.
  2. Obtain clear Indian tax classification (Section 115BBJ net winnings vs. Section 115BBH non-offsetting VDA).
  3. Within a strict pre-committed test budget, execute 10 demo trades, then **15–20 minimum-stake real trades across 2–3 stake sizes** (testing whether drag scales with size) + **1 real withdrawal**. Record entry quotes, actual fills, closing drag in bps, oracle source/lag, and withdrawal processing time.
- **Gate 0 Blocking Unknowns Checklist:**
  - Exact Performance Fee % (`0.10` floor vs. live rate) and fee-base cash flow (Variant A vs. B)
  - Auto Take-Profit availability (`Yes` / `Manual Close Only`)
  - Exact Holding Fee formula & start threshold for `5m–60m` holds
  - Exact Bust Price formula verified on live ticket UI
  - Empirical closing settlement drag $d_{\text{price}}$ (`median` / `p95` bps across 2–3 stake sizes)
  - Oracle feed source & `median` / `p95` divergence vs. Binance Spot/Perp & Pyth
  - Small real withdrawal completion time & status (§6.5)
  - India tax classification confirmed (`0%` / `30% net` / `30% gross-no-offset`)
- **Hard Kill:** Abort Moon.com if withdrawal fails/stalls, closing drag is erratic, or verified contract/tax math renders realistic edge unachievable.

### Gate 1a — Minimal Pilot Kill Test (3 Days, Built in `F:/moon tools`)
- **Scope:** Single-pair pilot **`BTCUSDT`**, **`30m` horizon**, **`+200%` target**, **`k = 3.0`** (plus Gate 0 fee/drag stress variants).
- **Deliverables:** Streaming `data_downloader.py` (Spot `1s`/`1m`, Futures `1m`/`aggTrades` → `1s`/`fundingRate`/`daily/metrics`), `simulator.py` (dual-proxy continuous barrier + lognormal latency + Auto-TP vs. Manual Close), 8-feature CUSUM builder, 3-class `LightGBM` + CPCV/DSR/PBO + stationary block bootstrap report.
- **Hard Kill / Gate to 1b:** Do not proceed to full sweep unless Gate 1a completes cleanly and demonstrates non-trivial out-of-sample pulse under realistic fees and `p95 = 6.0s` latency.

### Gate 1b — Pooled Multi-Horizon Falsification (5–7 Days, Conditional on Gate 1a Pulse)
- **Scope:** Pool **`BTCUSDT` + `ETHUSDT` + `SOLUSDT`** across `{5m, 15m, 30m, 60m}` × `{+100%, +200%, +300%}` with `k = 3.0` primary (`2.5, 3.5` sensitivity-only), counting every configuration in `N_trials` for DSR.
- **Hard Kill / Fork:** If no pre-registered horizon/target passes `5th-pct bootstrap net EV > 0` at `p95 = 6.0s` latency across worst-case proxy (`DSR > 0.95`, `PBO < 0.20`, $N_{\text{eff}} \ge 200$ per horizon / $\ge 1,000$ pooled, confirmed on the untouched 3-month holdout), **stop Moon.com development** and fork the feature/validation pipeline to a real crypto futures API exchange.

### Gate 2 — Live Basis & Reaction Calibration (5–7 Days, Conditional on Gate 1b Pass)
- **Deliverables:** Native `asyncio` Binance/Bybit + Pyth Hermes recorder using `ts_recv_ns` + 50-trial HUD reaction-time benchmark. Re-run Gate 1b simulator with measured basis and empirical reaction latency.
- **Hard Kill:** Kill if measured basis divergence or p95 reaction lag flips net EV negative.

### Gate 3 — Standalone Shadow HUD → Tiny Live (2–4 Weeks, Conditional on Gate 2 Pass)
- **Deliverables:** Standalone `127.0.0.1` FastAPI + WebSocket HUD (reference price, safe basis tolerance band, calibrated EV, target $+G$, $L^*$, daily stake cap, CUSUM/Bayesian SPC kill-switch, SQLite WAL / single-writer DuckDB audit log). Complete **`200+` shadow signals** for calibration parity, then **`50–100` minimum-stake live trades** for execution/settlement parity before scaling.
