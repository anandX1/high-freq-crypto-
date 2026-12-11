# Crypto Directional Co-Pilot (V1) — Architecture & Falsification Design Spec

**Date:** 2026-12-12  
**Revision:** v1.2 (Final Pre-Gate-1a Spec — Gemini 4 Patches + DeepSeek 6 Must-Fix / Should-Fix Reconciled)  
**Status:** Gate 0 Approved Manually; Gate 1a Ready to Implement & Run (`BTCUSDT`, `30m`, `+200%`, `k = 3.0`, 9-Month Train/CPCV Only; Final 3 Months Locked)  
**Target Workspace:** `F:/moon tools`  
**Target Environment:** Windows x86_64, `uv`-managed Python 3.12 virtual environment (CPU-first; 4 GB GTX 1650 VRAM unused in V1)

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
- **Hard Fork Rule:** If **Gate 0**, **Gate 1a**, or **Gate 1b** fails net positive expected value under Moon.com's exact contract and jurisdiction constraints, **stop Moon.com development immediately** and pivot the pipeline to an order-book crypto futures exchange with low/zero maker fees and API execution.

---

## 2. Venue Contract Specification & Math

All Gate 1 simulations and Gate 3 live EV checks must model Moon.com's **continuous-barrier, time-truncated settlement contract**:

### 2.1 Contract Parameters & Cash-Flow Variants (`fee_inside` Parameterized)
- **Assets in Scope:** `BTC`, `ETH`, `SOL`. Platform-native RNG assets (`ORBT`, `TITN`) are permanently excluded on economic and compliance grounds.
- **Opening Fee (`f_open = 0.01`, 1% of stake) — Explicit Variant A & B Formulas:**
  - **Variant A (`fee_inside = False`, Additive Fee):** Total debit `1.01` (`1.00` active stake + `0.01` fee).
    - Net Target / Exit PnL (for gross stake return $r_{\text{gross}}$): $(1 - f_{\text{perf}})\max(r_{\text{gross}}, 0) + \min(r_{\text{gross}}, 0) - 0.01 - f_{\text{hold}}(T)$
    - Bust Net PnL: `-1.01`
  - **Variant B (`fee_inside = True`, Fee Deducted from Stake):** Total debit `1.00` (`0.99` active stake + `0.01` fee).
    - Net Target / Exit PnL: $0.99 \cdot [(1 - f_{\text{perf}})\max(r_{\text{gross}}, 0) + \min(r_{\text{gross}}, 0)] - 0.01 - f_{\text{hold}}(T)$
    - Bust Net PnL: `-1.00`
  Gate 0 verifies exact wallet balance deltas on live tickets (and whether $f_{\text{perf}}$ applies to gross vs. net-of-opening-fee profit); Gate 1 parameterizes `fee_inside` and reports the harsher variant until confirmed.
- **Performance Fee ($f_{\text{perf}}$):** `0.10` is the **best-case floor** (minimum 10% on positive realized profit). Gate 1 stresses `f_perf ∈ {0.10, 0.15, 0.20}` until Gate 0 verifies the live fee schedule.
- **Holding Fee ($f_{\text{hold}}(T)$):** Dynamic periodic charge if open past platform threshold (~8 hours); verified in Gate 0 for 5m–60m holds.
- **Entry & Exit Settlement Drag ($d_{\text{entry}}, d_{\text{exit}}$):** Empirical adverse quote/execution variance measured in **price decimal** (`bps / 10_000`), applied **inside leverage $L^*$**:
  - Effective entry price moves adversely by $d_{\text{entry}}$:
    - Long: $P_{\text{entry}} = P_{\text{ref}}(t_{\text{entry}}) \cdot (1 + d_{\text{entry}})$
    - Short: $P_{\text{entry}} = P_{\text{ref}}(t_{\text{entry}}) \cdot (1 - d_{\text{entry}})$
  - Effective exit price moves adversely by $d_{\text{exit}}$ inside $L^*$ on **both** Target/Manual Close and Time-Truncated exits.
- **Target Execution Mode (Auto-TP vs. Manual Close + Exit Miss Probability):** Gate 0 confirms whether Moon.com offers server-side automatic Take-Profit at $+G$.
  - *Auto-TP:* $+G$ triggers instantaneously on barrier touch (adjusted for $d_{\text{exit}}$ inside $L^*$, giving $r_{\text{gross}} = G - L^* \cdot d_{\text{exit}}$).
  - *Manual Close Only:* Reaching $+G$ triggers an exit delay $\Delta_{\text{exit}} \sim \text{Lognormal}(p_{50}=2.5\text{s}, p_{95}=6.0\text{s})$ plus an **exit miss probability** ($p_{\text{miss}} = 0.05$ baseline, `0.10` stress, where missed alerts hold onward to Bust or $T$). **Label/Outcome Collision Rule:** If $+G$ is touched and Bust occurs during $\Delta_{\text{exit}}$ before manual close lands, both the label and realized PnL are strictly **Bust**, never Target. Until Gate 0 confirms, Gate 1 reports **both** Auto-TP and Manual-Close results.
- **Bust Knockout:** Momentary touch of the Bust Price at any instant inside $[t_{\text{entry}}, t_{\text{exit}}]$ settles immediately as a full Bust loss.

### 2.2 Time-Truncated Exit, Breakeven & Volatility-Scaled Leverage ($L^*$)
- **Time-Truncated Exit at $T$ (neither barrier hit):** Let $r_{\text{price}}$ be the signed directional price return from $P_{\text{entry}}$ to $P(t_{\text{entry}} + T)$. Gross stake return is:
  $$r_T = L^* \cdot (r_{\text{price}} - d_{\text{exit}})$$
  Bounded below at `-1.00` (cannot lose more than active stake), then passed through Variant A/B fee equations.
- **Driftless Random-Walk Reference (pure Auto-TP barrier hits before truncation, Variant A, $f_{\text{perf}}=0.10$, zero drag):**
  - Breakeven win rate: $p^* = \frac{1.01}{0.90G + 1.00}$
  - Fair random-walk barrier probability: $p_0 = \frac{1}{1 + G}$
  - Expected random-walk stake PnL: $E[\text{PnL}_{\text{rw}}] = -\left(0.01 + 0.10 \cdot \frac{G}{1 + G}\right)$ (`-6.00%` at `+100%`, `-7.67%` at `+200%`, `-8.50%` at `+300%`).
- **Volatility-Scaled Leverage Rule ($L^*$ — No Clip-Up, Breakout-Safe):**
  Defined identically in backtest and live using completed trailing 1m log returns:
  - $\sigma_H^{\text{short}}$: realized std of 1m log returns over $\max(60\text{m}, 2H)$, scaled by $\sqrt{H}$.
  - $\sigma_H^{\text{24h}}$: realized std of 1m log returns over trailing 24h (1,440 1m bars), scaled by $\sqrt{H}$.
  - $\sigma_{\text{safe}} = \max(\sigma_H^{\text{short}}, \sigma_H^{\text{24h}})$ (logged sensitivity checks against $\sigma_H^{\text{short}}$ and $\sigma_H^{\text{24h}}$ individually).
  - Primary multiplier $k = 3.0$ ($k \in \{2.5, 3.5\}$ sensitivity-only, never selectable):
    $$L_{\text{raw}} = \left\lfloor \frac{1}{k \cdot \sigma_{\text{safe}}} \right\rfloor$$
  - **Hard Gate (never clip up from below):**
    - If $L_{\text{raw}} < 5 \implies$ emit **`NO-TRADE`** immediately.
    - Else $L^* = \min(L_{\text{raw}}, 100)$.
    - If expected gross move at safe Bust distance cannot cover $\frac{f_{\text{open}}}{L^*}$ plus $d_{\text{entry}} + d_{\text{exit}}$, emit **`NO-TRADE`**.

### 2.3 Jurisdiction & Tax Sensitivity (India)
Gate 0 must obtain written tax classification between online gaming net-winnings treatment (**Section 115BBJ**) and non-offsetting VDA transfer treatment (**Section 115BBH / 194S TDS** — noting Moon.com is an Anjouan-licensed gaming product, so 194S may not apply). Gate 1 reports post-tax EV sensitivity across **`0%` (pre-tax)**, **`30%` on net portfolio winnings**, and **`30%` per winning bet with zero loss offset** (`+200%` breakeven rises from `36.1%` to `~44.6%`). Do not hard-kill Gate 1 on an unverified tax assumption; resolve tax classification in Gate 0 before meaningful capital exposure.

---

## 3. Compliance & Security Red Lines

1. **Zero Automation:** Manual clicking by the user only. No DOM clickers, no headless browser scripts, no private endpoint scraping.
2. **No Browser Extension:** The V1 HUD (Gate 3) is strictly a standalone local web app bound to `127.0.0.1` with a local auth token and zero DOM access to Moon.com.
3. **No Manual Quote Typing:** Entering Moon.com quotes into the HUD adds 4–8s of lag. The HUD displays the live reference price alongside a **maximum safe basis tolerance band** for visual confirmation.
4. **Public Basis Features vs. Prohibited Oracle-Lag Exploitation:** Public Binance/Bybit perpetual-spot basis and funding rates are standard forecasting features (`perp_spot_basis_bps_aligned`). Exploiting stale or erroneous Moon.com oracle quotes is strictly forbidden; cross-venue/oracle basis monitoring in Gate 2–3 is used solely as a risk suppression gate.

---

## 4. Lean V1 Architecture & Stack

### 4.1 Included vs. Deferred Tools

| Layer | V1 Specification | Deferred / Cut (Revisit Only After Gate 3 Ablation) |
| :--- | :--- | :--- |
| **Environment** | `uv`-managed Python 3.12 venv (`F:/moon tools/.venv`) | Multi-env Cython/Qlib setups; `--pre` pre-release wheels |
| **Gate 1a Data (Pilot)** | `data.binance.vision` (9 months `BTCUSDT`, holding final 3 months locked): Spot `1s` & `1m` klines, USD-M Futures `1m` klines, `fundingRate`, and `daily/metrics` (5m OI & ratios) | Multi-GB `aggTrades` downloads upfront in Gate 1a; `ETH`/`SOL` until Gate 1a passes |
| **Gate 1b Data (Expanded)** | Add `ETHUSDT`, `SOLUSDT` + `BTCUSDT` `futures/um` `aggTrades` streamed to `1s` Futures Parquet (60d+ or full sample) + Pyth / basis stress | Uncompressed raw CSV/ZIP retention; paid L2 archives |
| **Gate 2+ Live Feed** | Native Python `asyncio` WebSockets (Binance, Bybit) + Pyth Hermes SSE; `ccxt` for REST backfill only | `NautilusTrader` 2.x, `Lean` |
| **ETL & Simulation** | `polars` + `duckdb` for streaming Parquet ETL; standalone **`numba` `@njit`** path-dependent `1s` barrier simulator (`NUMBA_THREADING_LAYER=workqueue`); batch `pandera` offline | `vectorbt`, per-tick `pandera` DataFrames |
| **Storage & Audit** | Immutable partitioned Parquet + `duckdb` (single-writer append / read-only readers) or SQLite WAL for concurrent HUD writes; Git commit + data manifest | `ArcticDB`, `QuestDB`, `ClickHouse`, `Druid`, `Pinot`, `TimescaleDB`, `Dolt` |
| **Modeling & EV** | `LightGBM` **3-class classifier** (`Bust`, `Time-Out`, `Target`) with horizon-scaled CUSUM sampling + rolling Platt/Dirichlet calibration + fold-internal $\widehat{E}_{\text{fold}}[\text{PnL}_{\text{target}}], \widehat{E}_{\text{fold}}[\text{PnL}_{\text{timeout}}]$ + stationary block bootstrap | `Chronos-Bolt`, `Qlib`, Euclidean Dissimilarity Index, daily auto-swapping retrainer |
| **Risk & HUD (Gate 3)** | Standalone `127.0.0.1` FastAPI + WebSocket HUD; 5th-percentile lower-bound EV gate; fractional Kelly capped by daily stake limit; CUSUM/Bayesian SPC kill-switch | Chrome Side Panel extension, fixed N-loss streak kill-switches |

### 4.2 Dataflow Pipeline

```mermaid
flowchart TD
    BV["Gate 1a: Binance Vision 9-Month BTCUSDT Archive (Months 10-12 Strictly Locked)"] --> STREAM["Stream Spot 1s Zips -> Compressed 1s Parquet (Drop Raw CSV/ZIP)"]
    STREAM --> NORM["Normalize Spot post-2025 us -> ms; Metrics LOCF Only <= 30m Stale"]
    NORM --> PAN["Offline Pandera Partition Checks"]
    PAN --> FE["Point-in-Time Watermarked 8-Feature Builder (Same-Hour Diurnal Volume Shock)"]
    FE --> CUSUM["Horizon-Scaled CUSUM Sampler (H) + Cooldown Per (Asset, Side) + Uniqueness"]
    CUSUM --> SIM["Numba 1s Continuous-Barrier Simulator (Variants A/B, d_entry/d_exit, Auto-TP & Manual Close, Basis Stress)"]
    SIM --> CV["CPCV + 3-Class LightGBM + Stationary Block Bootstrap Realized PnL + DSR/PBO"]
    CV -->|"Gate 1a PASS (Trial #1 Logged)"| G1B["Gate 1b: Pool BTC+ETH+SOL + Futures aggTrades 1s + 3m Untouched Holdout"]
    CV -->|"Gate 1a/1b FAIL"| FORK["Hard Fork: Pivot Pipeline to Real API Crypto Futures Exchange"]
    G1B -->|"Gate 1b PASS"| G2["Gate 2: Asyncio WS Recorder + 50-Trial Reaction Benchmark"]
    G2 -->|"PASS"| G3["Gate 3: 127.0.0.1 HUD (50-100 Shadow -> 50-100 Tiny Live)"]
```

---

## 5. Pre-Registered Hypothesis, Horizon-Scaled CUSUM & 8-Feature Budget

### 5.1 Pre-Registered Edge Hypothesis
- **Inefficiency:** Volatility-compression breakout & leveraged-positioning cascade expansion on `BTCUSDT` (Gate 1a pilot: `30m`, `+200%`), expanding in Gate 1b to `{5m, 15m, 30m, 60m} × {+100%, +200%, +300%}` across `BTCUSDT`, `ETHUSDT`, and `SOLUSDT`.
- **Economic Mechanism:** Extended low-volatility compression lowers realized $\sigma$, encouraging crowded leveraged perpetual positioning (elevated 30d funding z-scores and rising open interest). When a high-volume directional breakout impulse triggers, forced stop-outs and liquidations generate sustained multi-minute tail continuation suited to convex barrier targets.
- **Counterparty / Flow:** Over-leveraged perpetual traders stopped out or liquidated during regime transitions.
- **Decay & Latency Survival:** Multi-minute structural repricing survives `p50 = 2.5s` / `p95 = 6.0s` human reaction lag.

### 5.2 Horizon-Scaled CUSUM & Cooldown Specification
- Computed on completed 1m Spot log returns $r_t$ with trailing 24h 1m volatility $\sigma_{\text{24h}, 1\text{m}}$:
  $$h_t(H) = c \cdot \sigma_{\text{24h}, 1\text{m}} \cdot \sqrt{\frac{H}{5}}, \quad c = 2.5 \text{ (primary)}$$
  At `H = 30m`, $\sqrt{30/5} \approx 2.45$, raising threshold to $\approx 6.12\,\sigma_{\text{24h}, 1\text{m}}$ so triggers occur roughly every `~35–40m` under a random walk rather than every `~5–6m`.
- **Cooldown / Non-Overlapping Active Position Rule:** Enforce minimum spacing $\ge H$ (no overlapping active triggers) per `(asset, side)`, and log mean inter-event spacing alongside $N_{\text{eff}}$.
- **Compression Conditioning:** CUSUM captures the breakout impulse while LightGBM learns compression conditioning from `rv_ratio_5m_60m` and `atr_pct_rank_24h`; additionally log one pre-registered trial conditioning triggers explicitly on `atr_pct_rank_24h < 0.40`.

### 5.3 Locked 8-Feature Budget (Strictly Point-in-Time)
1. `rv_ratio_5m_60m`: 5m realized volatility divided by 60m realized volatility (from completed 1m bars).
2. `atr_pct_rank_24h`: Percentile rank of 15m ATR / close over trailing 24h completed bars.
3. `ema_slope_15m_aligned`: `side * ema_slope_15m` (normalized slope of EMA(20) over trailing 3 completed 15m bars).
4. `signed_vol_imb_5m_aligned`: `side * (2 * taker_buy_vol_5m - vol_5m) / vol_5m` from completed Futures 1m klines.
5. `volume_shock_5m`: `log1p(vol_5m)` z-score relative to the trailing **30-day same-UTC-hour** distribution (removes diurnal Asia vs. US open bias).
6. `perp_spot_basis_bps_aligned`: `side * (futures_close - spot_close) / spot_close * 10000` at latest completed 1m bar.
7. `funding_rate_z30d_aligned`: `side * zscore_30d(funding_rate)` over trailing 30 days (**90 settlements** at 8h cadence, stamped strictly post-settlement).
8. `oi_change_15m_pct`: 15-minute percentage change in `sum_open_interest` from `futures/um/daily/metrics` (stamped at `create_time + 5m + 10s`; **LOCF-only** up to `30m` max staleness on missing intervals, never backward-filled; verify 12-month history depth on download).
*(Plus `asset_id` categorical when pooling BTC/ETH/SOL in Gate 1b.)*

### 5.4 3-Class Meta-Labeling & Realized-PnL EV Gate
LightGBM predicts calibrated probabilities $(p_{\text{bust}}, p_{\text{timeout}}, p_{\text{target}})$ on signed CUSUM triggers:
$$\widehat{\text{EV}} = p_{\text{target}} \cdot \widehat{E}_{\text{fold}}[\text{PnL}_{\text{target}}(L^*)] + p_{\text{bust}} \cdot \text{PnL}_{\text{bust}} + p_{\text{timeout}} \cdot \widehat{E}_{\text{fold}}[\text{PnL}_{\text{timeout}}]$$
where both $\widehat{E}_{\text{fold}}[\text{PnL}_{\text{target}}]$ and $\widehat{E}_{\text{fold}}[\text{PnL}_{\text{timeout}}]$ are estimated strictly inside training folds (accounting for random $L^*$, $d_{\text{exit}}$, and manual-close latency/miss risk). All CPCV, DSR/PBO, and stationary block bootstrap 5th-percentile EV evaluations are computed strictly on **realized simulated trade PnL**, never predicted EV.

---

## 6. Anti-Leakage, Statistical & Latency Protocol

1. **Streaming Ingestion & Timestamp Normalization:**
   - Stream `1s` Spot ZIPs directly into compressed Parquet (`[ts_ms, open, high, low, close]`) and delete raw ZIP/CSV immediately. Verify actual history depth of `futures/um/daily/metrics` at download time.
   - Normalize post-`2025-01-01` Binance Spot **microseconds** (`ts_us -> ts_ms`) alongside Futures **milliseconds**; validate monotonic `ts_ms` via batch Pandera checks.
2. **Oracle & Basis Stress Modeling:**
   - In Gate 1a (`BTCUSDT` pilot), evaluate Spot `1s` paths **plus** a basis-stress barrier shift parameterized from empirical Futures `1m` vs. Spot `1m` high/low divergence.
   - In Gate 1b (if Gate 1a passes), stream `BTCUSDT` `futures/um` `aggTrades` to `1s` Futures Parquet (60d+ or full depth) and add Pyth/basis-shift stress, reporting worst-case EV.
3. **Point-in-Time Watermarks & Anti-Overlap:**
   - No feature at $t_0$ may read any bar closing after $t_0 - \text{feed\_latency\_ms}$. All scalers/calibrators fit strictly inside training folds.
   - Horizon-scaled CUSUM + `(asset, side)` cooldown + López de Prado uniqueness weights control overlap; report $N_{\text{eff}}$ and mean inter-event spacing.
4. **Endogenous Latency & Conservative Ties:**
   - Entry executes at $t_{\text{entry}} = t_0 + \Delta_{\text{entry}}$ ($\Delta \sim \text{Lognormal}$, `p50 = 2.5s`, `p95 = 6.0s`, plus `10.0s` stress and requote/non-execution rate).
   - Manual Close adds $\Delta_{\text{exit}}$ + $p_{\text{miss}}$. Any `1s` bar touching both Bust and $+G$ resolves as **Bust first**.
5. **DSR / PBO Metric Consistency & Power:**
   - Compute **CPCV**, **DSR (`> 0.95`)**, and **PBO (`< 0.20`)** consistently on **per-event realized net PnL Sharpe** across all logged trials (counting Gate 1a as **Trial #1**), alongside stationary block bootstrap **5th-percentile net EV**.
   - Compute **Minimum Detectable Edge (MDE)** per horizon: any horizon with `MDE > expected edge` is labeled **inconclusive** rather than passed; report **per-asset** (`BTC`, `ETH`, `SOL`) metrics separately alongside pooled results, and keep the **final 3 months** completely untouched until Gate 1b's single final check.

---

## 7. Phased Gate Execution Plan

### Gate 0 — Venue, Legal & Tax Verification (2–5 Calendar Days, Manual by User, Approved Now)
- **Deliverables:** Confirm Fee Schedule §9.2 (`f_perf`), Variant A vs. B cash flow, gross vs. net fee base, Auto-TP vs. Manual Close availability, holding fee cadence, live Bust Price formula, and written Indian tax classification (`115BBJ` vs. `115BBH/194S`). Within a pre-committed cap, run 10 demo trades, **15–20 minimum-stake real trades across 2–3 stake sizes** (checking size-dependent closing drag), and **1 real withdrawal**.
- **Hard Kill:** Abort Moon.com if withdrawal stalls/fails, closing drag is erratic, or verified contract/tax math renders realistic edge unachievable.

### Gate 1a — Minimal Pilot Kill Test (3 Days, Ready to Build Now in `F:/moon tools`)
- **Scope:** **`BTCUSDT`**, **`30m`**, **`+200%`**, **`k = 3.0`** on **months 1–9 only** (final 3 months strictly untouched).
- **Deliverables:** Streaming `data_downloader.py`, `numba` `@njit` continuous `1s` barrier `simulator.py` (Variants A & B, `d_entry`/`d_exit`, Auto-TP & Manual Close + exit miss, `f_perf ∈ {0.10, 0.15, 0.20}`, basis stress), 8-feature horizon-scaled CUSUM builder, 3-class `LightGBM` + CPCV + DSR/PBO + stationary block bootstrap report + Trial #1 ledger entry.
- **Pre-Registered Gate 1a Pass Criteria (Go to Gate 1b):**
  - All integrity & leakage unit tests pass, $N_{\text{eff}} \ge 200$, non-degenerate target recall (`> 25%`), AND
  - CPCV calibrated Brier Skill Score `BSS > 0`, AND
  - Worst-case (across basis-stressed Spot `1s` and Manual-Close/Auto-TP until Gate 0 resolves) CPCV point-estimate net EV beats random-walk baseline (`-7.67%` at `+200%`) with stationary block bootstrap 5th-percentile EV `> -5.0%` at `p95 = 6.0s` latency.

### Gate 1b — Pooled Multi-Horizon Falsification (5–7 Days, Conditional on Gate 1a Pass)
- **Scope:** Pool **`BTCUSDT` + `ETHUSDT` + `SOLUSDT`** across `{5m, 15m, 30m, 60m}` × `{+100%, +200%, +300%}` (`k = 3.0` primary; `2.5, 3.5` sensitivity-only), add Futures `aggTrades`-derived `1s` proxy + per-asset reporting + MDE check, count all trials in `DSR`, and perform **single-look evaluation** on the locked final 3-month holdout.
- **Hard Kill / Fork:** If no horizon/target achieves `5th-pct bootstrap net EV > 0` at `p95 = 6.0s` latency across worst-case proxy (`DSR > 0.95`, `PBO < 0.20`, $N_{\text{eff}} \ge 1,000$ pooled / MDE-checked per horizon, confirmed on 3-month holdout), **stop Moon.com development** and fork the pipeline to a real crypto futures API exchange.

### Gate 2 — Live Basis & Reaction Calibration (5–7 Days, Conditional on Gate 1b Pass)
- **Deliverables:** Native `asyncio` Binance/Bybit + Pyth Hermes recorder (`ts_recv_ns`) + 50-trial HUD reaction benchmark; re-run Gate 1b simulator with empirical latency/basis distributions.

### Gate 3 — Standalone Shadow HUD → Tiny Live (2–4 Weeks, Conditional on Gate 2 Pass)
- **Deliverables:** Standalone `127.0.0.1` FastAPI + WebSocket HUD (reference price, safe basis band, EV, $+G$, $L^*$, daily stake cap, CUSUM SPC kill-switch, SQLite WAL / single-writer DuckDB audit). Complete **`50–100` shadow signals** for calibration/mechanics parity, then **`50–100` minimum-stake live trades** for execution parity before scaling.
