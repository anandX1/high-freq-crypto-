# Quantitative Research Methodology & Gate 1a Empirical Findings

**Author:** Anand Kumar  
**Repository:** [anandX1/high-freq-crypto-](https://github.com/anandX1/high-freq-crypto-)  
**Study Status:** Gate 1a Pilot Complete — Hypothesis Falsified on House-Banked Barrier Contracts (`KILL_OR_PIVOT_EXCHANGE`)

---

## Abstract

Most open-source algorithmic trading repositories showcase tuned equity curves without modeling real venue microstructure, execution latency, non-stationarity, or multiple-testing inflation. This research repository implements a **falsification-first quantitative pipeline** for high-resolution cryptocurrency data (`1s` klines, `1m` spot/perpetual bars, 8h funding rates, and 5m open-interest metrics from Binance Vision) paired with a Numba-accelerated continuous-barrier contract simulator, Combinatorial Purged Cross-Validation (CPCV), sample-uniqueness weighting, stationary block bootstrapping, and Deflated Sharpe Ratio / Probability of Backtest Overfitting (DSR / PBO) governance.

In our pre-registered **Gate 1a pilot** (`BTCUSDT`, `30m` horizon, `+200%` convex target vs. `-100%` Bust knockout, `9` months from `2025-12` to `2026-08` across `23,673,600` 1-second bars and `8,448` horizon-scaled CUSUM triggers), we demonstrate empirically that **retail volatility-breakout forecasting fails to overcome house-banked leveraged barrier fees (`1%` stake fee, `10%–20%` profit fee, `6.76 bps` p95 basis stress, and `p95 = 6.0s` execution delay)**, yielding negative out-of-sample Brier Skill (`BSS = -0.0034`) and unfiltered stake EV of **`-11.11%` to `-13.35%`** per trade. Following our pre-registered kill rule, development for house-banked barrier venues is halted in favor of low/maker-fee order-book futures exchanges.

---

## 1. Contract Mathematics & Why Micro-Scalping Fails

Consider a leveraged directional barrier bet with stake $1$, opening fee $f_{\text{open}} = 0.01$, realized-profit performance fee $f_{\text{perf}} \ge 0.10$, entry/exit price settlement drag $d_{\text{entry}}, d_{\text{exit}}$, and a path-dependent Bust Price at adverse return $-1 / L^*$:

- **Symmetric Scalp Exit ($\pm g$ of stake, zero drag):**
  $$p^* = \frac{l + 0.01}{0.90g + l}$$
  At $\pm 5\%$ of stake, breakeven win rate is **$63.2\%$**; at $\pm 10\%$, **$57.9\%$**.
- **Asymmetric Convexity ($+G$ vs. Bust $-1.00$):**
  Under Variant A (additive `1%` fee, total debit `1.01`) at $f_{\text{perf}} = 0.10$, breakeven is:
  $$p^* = \frac{1.01}{0.90G + 1.00}$$
  Under a driftless continuous random walk ($p_0 = \frac{1}{1+G}$), expected stake PnL before closing drag or time truncation is:
  $$E[\text{PnL}_{\text{rw}}] = -\left(0.01 + 0.10 \cdot \frac{G}{1+G}\right)$$
  yielding **`-6.00%`** at `+100%`, **`-7.67%`** at `+200%`, and **`-8.50%`** at `+300%` (climbing further when `p_perf > 0.10`, exit latency triggers manual-close slippage, or non-offsetting tax applies).

### Breakout-Safe Dynamic Leverage ($L^*$)
Sizing leverage off compressed short-term volatility right before an anticipated breakout places the Bust barrier inside routine expansion wicks. We enforce:
$$\sigma_{\text{safe}} = \max(\sigma_H^{\text{short}}, \sigma_H^{\text{24h}}), \qquad L_{\text{raw}} = \left\lfloor \frac{1}{k \cdot \sigma_{\text{safe}}} \right\rfloor \quad (k = 3.0)$$
With **no upward clipping**: if $L_{\text{raw}} < 5$, the system emits `NO-TRADE`; otherwise $L^* = \min(L_{\text{raw}}, 100)$.

---

## 2. Anti-Leakage & Statistical Validation Guarantees

1. **Binance Spot Jan-2025 Microsecond Normalization:** Automatically converts mixed 13-digit millisecond (`< 2025-01-01`) and 16-digit microsecond (`>= 2025-01-01`) Spot timestamps to canonical UTC `ts_ms`.
2. **Strict Point-in-Time Watermarks (`ts_ms`):** Every `1m` feature row is stamped at `close_ts_ms + 1 + 500ms`. Open interest (`futures/um/daily/metrics`, 5m cadence) carries a `+5m + 10s` availability watermark and enforces **Last-Observation-Carried-Forward (LOCF) only** up to a `30m` max staleness threshold (`null` beyond `30m`, zero backward-fill).
3. **Diurnal-Adjusted Breakout Features (Locked 8-Feature Budget):**
   - `rv_ratio_5m_60m`, `atr_pct_rank_24h`, `ema_slope_15m_aligned`, `signed_vol_imb_5m_aligned`, `volume_shock_5m` (log-volume z-score vs. trailing 30-day **same-UTC-hour** distribution), `perp_spot_basis_bps_aligned`, `funding_rate_z30d_aligned` (90 eight-hour settlements), and `oi_change_15m_pct`.
4. **Horizon-Scaled CUSUM + Cooldown:** Two-sided volatility-normalized CUSUM threshold $h_t(H) = 2.5 \cdot \sigma_{\text{24h},1\text{m}} \cdot \sqrt{H / 5}$ with per-side `30m` non-overlapping cooldown.
5. **CPCV + Uniqueness + Bootstrap EV:** 6-group `C(6,2) = 15`-path Combinatorial Purged Cross-Validation with full label-interval purging and `30m` embargo; López de Prado sample-uniqueness weights (`N_eff`); 3-class `LightGBM` (`Bust`, `Time-Out`, `Target`) with fold-internal Platt calibration; Politis–Romano stationary block bootstrap 5th-percentile EV; and DSR / PBO across all trials.
6. **Untouched 3-Month Holdout Lock:** Programmatic guard (`validate_holdout_lock`) blocks any ingestion or evaluation touching months `2026-09` through `2026-11` during Gate 1a.

---

## 3. Gate 1a Empirical Results (`BTCUSDT`, `2025-12` – `2026-08`)

- **Dataset Scale:** `23,673,600` Spot `1s` bars · `394,560` Spot & Futures `1m` bars · `822` funding records · `78,912` 5m OI snapshots (`0` missing metrics days).
- **Triggers & Leverage:** `8,448` CUSUM events (`46.5 min` mean spacing, `0.00% NO-TRADE`, `median L* = 99x`), effective sample size **`N_eff = 7,315.0`**.
- **Empirical Spot-vs-Futures `1m` Basis Stress (p95):** `6.76 bps`.
- **Multiple-Testing Diagnostics:** `DSR = 0.000`, `PBO = 1.000`.

| Scenario | $N_{\text{eff}}$ | Taken | BSS | Target Recall | Realized EV | Boot p05 EV | Unfiltered EV (0% / net 30% / gross 30%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `auto_tp_varA_f10_p95` | 7315.0 | 1 | -0.0034 | 0.000 | -0.0193 | nan | -0.1111 / -0.1111 / -0.1272 |
| `auto_tp_varB_f10_p95` | 7315.0 | 1 | -0.0034 | 0.000 | -0.0192 | nan | -0.1101 / -0.1101 / -0.1260 |
| `manual_varA_f10_p95` | 7315.0 | 0 | -0.0033 | 0.000 | nan | nan | -0.1112 / -0.1112 / -0.1272 |
| `manual_varB_f10_p95` | 7315.0 | 0 | -0.0033 | 0.000 | nan | nan | -0.1101 / -0.1101 / -0.1260 |
| `manual_varB_f15_p95` | 7315.0 | 0 | -0.0033 | 0.000 | nan | nan | -0.1132 / -0.1132 / -0.1282 |
| `manual_varA_f20_10s` | 7315.5 | 0 | -0.0032 | 0.000 | nan | nan | -0.1335 / -0.1335 / -0.1466 |
| `manual_varA_f10_p95_compressed` | 1932.7 | 0 | -0.0168 | 0.000 | nan | nan | -0.1136 / -0.1136 / -0.1239 |

**Interpretation & Verdict (`KILL_OR_PIVOT_EXCHANGE`):**
1. Across all `8,448` events (`N_eff = 7,315.0`), out-of-fold calibrated Brier Skill Score remained negative (`-0.0032` to `-0.0168`), confirming that public `1m` breakout/funding/OI signals carry zero out-of-sample tail predictive edge above unconditional base rates after real costs and `p95 = 6s` latency.
2. The fold-internal EV gate worked exactly as designed—refusing to fire (`Taken = 0` under Manual Close, `Taken = 1` under Auto-TP) rather than forcing false positives.
3. Unfiltered stake EV of `-11.01%` to `-13.35%` (`-12.60%` to `-14.66%` under non-offsetting 30% tax) confirms that high-leverage house-banked barrier bets impose an insurmountable fee + knockout drag at medium horizons.

---

## 4. Next Phase: API Order-Book Futures Pivot

Because the data pipeline, point-in-time watermarks, CUSUM sampler, CPCV/uniqueness engine, and DSR/PBO ledger are modular and venue-agnostic, the next research phase pivots the same infrastructure toward **order-book crypto perpetual futures exchanges** with zero/low maker fees (`-0.5` to `2 bps`) and programmatic execution—eliminating the `1%` stake opening fee, `>=10%` profit fee, Bust knockout, and human reaction delay.
