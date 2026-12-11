# High-Freq Crypto: Falsification-First Quantitative Research & Continuous-Barrier Backtesting Engine

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/badge/uv-managed-6e40c9.svg)](https://docs.astral.sh/uv/)
[![Tests](https://img.shields.io/badge/tests-74%20passed-brightgreen.svg)](tests/)
[![Release](https://img.shields.io/badge/release-v0.2.0-orange.svg)](https://github.com/anandX1/high-freq-crypto-/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Methodology](https://img.shields.io/badge/validation-CPCV%20%2B%20DSR%20%2B%20PBO-informational.svg)](docs/RESEARCH_METHODOLOGY.md)

Open-source quantitative finance research framework by **Anand Kumar** for **leakage-free cryptocurrency backtesting, 1-second continuous-barrier & ATR triple-barrier simulation, and rigorous strategy falsification** using **Polars**, **Numba**, **Pandera**, **LightGBM**, and **Binance Vision** historical archives.

> **Pinned Research Reports & Simulation Artifacts:**
> - **[Visual Simulation Report & Sample Trade Trace](reports/SIMULATION_REPORT.md)** — 4-panel empirical chart comparison (`BTCUSDT` 9 months, `8,448` events) + 100-row sample CSV ([simulation_trades_sample.csv](reports/simulation_trades_sample.csv))
> - **[Phase 2a Report: Perpetual Futures ATR Triple-Barrier](reports/phase2a_summary.md)** — `KILL_1M_FEATURES_NEED_ORDERBOOK` (`8 / 14 / 20 bps` exchange fees + 8h funding)
> - **[Gate 1a Report: House-Banked Barrier Contracts](reports/gate1a_summary.md)** — `KILL_OR_PIVOT_EXCHANGE` (`1%` stake fee + `>=10%` profit fee + Bust knockouts)
> - **[Multiple-Testing Trial Ledger](reports/trial_ledger.jsonl)** & **[Research Methodology Paper](docs/RESEARCH_METHODOLOGY.md)**

---

## Empirical Simulation Showcase (`BTCUSDT`, `2025-12` – `2026-08`)

![BTCUSDT Empirical Simulation Results](reports/simulation_results.png)

> **Why Publish Negative Results Openly?** Most public trading bots mine parameters until backtests look profitable. This framework runs pre-registered trials across **`23,673,600` 1-second bars** (leaving `2026-09`–`2026-11` locked untouched) with purged `CPCV`, sample uniqueness $N_{\text{eff}}$, `Deflated Sharpe Ratio`, `Probability of Backtest Overfitting`, and stationary block bootstrap lower bounds. Both **Gate 1a** (`Moon.com` house-banked barrier contracts) and **Phase 2a** (`Binance/Bybit` 30m perpetual futures on `1m` public features) were cleanly falsified *before* risking live capital.

---

## Key Capabilities & Engineering Highlights

- **Streaming Binance Vision ETL (`polars` + `pandera`):** Streams Spot `1s`/`1m` klines, USD-M Futures `1m` klines, 8h `fundingRate`, and 5m `daily/metrics` (open interest & positioning ratios) directly into ZSTD-compressed Parquet without keeping gigabytes of raw CSV/ZIPs on disk.
- **Jan-2025 Microsecond Epoch Fix:** Automatically normalizes mixed 13-digit millisecond and post-`2025-01-01` 16-digit microsecond Binance Spot timestamps to canonical UTC `ts_ms`.
- **Zero-Leakage Point-in-Time Features:** Enforces bar-close + feed-latency watermarks (`close_ts_ms + 1 + 500ms`), strict `LOCF <= 30m` staleness masking on 5m open interest, and same-UTC-hour trailing 30-day normalization on volume shocks (`volume_shock_5m`).
- **Horizon-Scaled CUSUM Event Sampling:** Volatility-normalized two-sided CUSUM ($h_t = c \cdot \sigma_{24\text{h},1\text{m}} \cdot \sqrt{H / 5}$) with per-side non-overlapping cooldowns and López de Prado sample-uniqueness weights ($N_{\text{eff}}$).
- **Dual Numba `@njit` 1-Second Path Simulators:**
  - `contract_sim.py` — House-banked leveraged barrier knockouts (`1%` stake + `10%–20%` profit fee, Bust-first ties, lognormal `p50=2.5s / p95=6.0s` human latency, 3-regime tax sensitivity).
  - `futures_sim.py` — Perpetual futures ATR triple-barrier simulator (`SL`-first ties, `(t_entry, t_exit]` 8h funding accrual, `8 / 14 / 20 bps` maker/taker fees, `0.5%` fractional-risk `1x–5x` sizing, gap slippage).
- **Anti-Overfitting Statistical Suite:** `C(6,2) = 15`-path **Combinatorial Purged Cross-Validation (CPCV)** with overlap purging & embargo, fold-internal calibrated 3-class `LightGBM`, **Politis–Romano stationary block bootstrap**, **DSR**, **PBO**, and append-only JSONL trial logging.

---

## Architecture Pipeline

```mermaid
flowchart TD
    BV["Binance Vision Archive (BTCUSDT Spot 1s/1m, Futures 1m, Funding, 5m OI)"] --> STREAM["Streaming ZIP -> ZSTD Parquet + SHA-256 Checksum + Spot us->ms Normalizer"]
    STREAM --> PAN["Batch Pandera Schema & Monotonicity Validation"]
    PAN --> FE["Point-in-Time Watermarked 8-Feature Builder (Same-Hour Diurnal Volume Shock)"]
    FE --> CUSUM["Horizon-Scaled CUSUM Event Sampler + Per-Side Cooldown"]
    CUSUM --> SIM1["Numba @njit 1s Barrier Sim (Gate 1a: Moon.com Contracts)"]
    CUSUM --> SIM2["Numba @njit 1s ATR Triple-Barrier Sim (Phase 2a: Perp Futures)"]
    SIM1 --> CV["Purged CPCV + 3-Class Calibrated LightGBM + Uniqueness Weights"]
    SIM2 --> CV
    CV --> STATS["Stationary Block Bootstrap p05 + DSR + PBO + Visual Showcase + Trial Ledger"]
```

---

## Side-by-Side Empirical Findings (`BTCUSDT`, `30m`, `8,448` Events)

| Study / Contract Model | Active Trades | Mean Unfiltered EV | Best OOS BSS | DSR / PBO | Pre-Registered Verdict |
| --- | ---: | ---: | ---: | --- | --- |
| **Gate 1a:** Moon.com Barrier (`Manual, 1% + 10% fees, p95=6s`) | `8,448` (`0%` skipped) | `-11.12%` / stake | `-0.0033` | `0.000` / `1.000` | `KILL_OR_PIVOT_EXCHANGE` |
| **Phase 2a:** Futures 2:1 ATR (`Taker 14 bps, 0.5% risk`) | `930` (`88.99%` sub-fee skipped) | `-0.357%` / equity | `-0.0246` | `0.000` / `0.748` | `KILL_1M_FEATURES_NEED_ORDERBOOK` |
| **Phase 2a:** Futures 1:1 ATR (`Taker 14 bps, 0.5% risk`) | `2,270` (`73.13%` sub-fee skipped) | `-0.332%` / equity | `-0.0053` | `0.000` / `0.748` | `KILL_1M_FEATURES_NEED_ORDERBOOK` |
| **Phase 2a:** Futures 1:1 ATR (`Maker 8 bps, 0.5% risk`) | `4,685` (`44.54%` sub-fee skipped) | `-0.224%` / equity | `-0.0005` | `0.000` / `0.748` | `KILL_1M_FEATURES_NEED_ORDERBOOK` |

> **Core Takeaway:** Pivoting from house-banked barrier bets to perpetual futures cut friction by **~30×–50×**, yet `BSS` stayed negative (`-0.0005` to `-0.0246`) across all scenarios — proving our 8 `1m`-bar features carry zero learnable edge at `30m` before risking a single live API order. Next research targets either **multi-hour swing horizons (`4h–1d`)** or **sub-minute `aggTrades`/order-book microstructure** for `2 bps` maker execution.

---

## Quickstart (Reproducible Local Setup)

Requires **Python 3.12** and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Clone repository
git clone https://github.com/anandX1/high-freq-crypto-.git
cd high-freq-crypto-

# 2. Provision isolated Python 3.12 environment & install dependencies
uv venv --python 3.12 .venv
uv sync --dev

# 3. Run the full 74-test verification suite (strict zero-warning mode)
uv run pytest -W error -v

# 4. Run Gate 1a (streams Binance Vision months 1..9 to ./data)
uv run python -m moon_copilot.run_gate1a --end-month 2026-11

# 5. Run Phase 2a (Perpetual Futures ATR falsification on cached data)
uv run python -m moon_copilot.run_phase2a --end-month 2026-11

# 6. Regenerate simulation charts, CSV sample, and visual report
uv run python -m moon_copilot.report_charts --end-month 2026-11 --sample-limit 100
```

*(Note on Windows: `moon_copilot/__init__.py` automatically sets `NUMBA_THREADING_LAYER=workqueue` before importing `numba` to avoid Python 3.12 Windows threading deadlocks.)*

---

## Repository Structure

```text
├── docs/
│   ├── RESEARCH_METHODOLOGY.md                # Mathematical derivations, Gate 1a & Phase 2a findings
│   └── superpowers/                           # Pre-build architecture specs & TDD execution plans
├── reports/
│   ├── SIMULATION_REPORT.md                   # Visual simulation showcase & sample trade trace
│   ├── simulation_results.png                 # 4-panel empirical comparison chart
│   ├── simulation_trades_sample.csv           # 100 real simulated BTCUSDT event rows
│   ├── gate1a_summary.md                      # Gate 1a Moon.com falsification table
│   ├── phase2a_summary.md                     # Phase 2a Perpetual Futures falsification table
│   └── trial_ledger.jsonl                     # Append-only multiple-testing audit log
├── src/moon_copilot/
│   ├── config.py                              # Locked study bounds & holdout date guard
│   ├── data/                                  # Streaming Binance Vision downloader & Pandera schemas
│   ├── features/                              # Point-in-time 8-feature builder & CUSUM sampler
│   ├── sim/                                   # Numba 1s barrier (contract_sim) & ATR futures (futures_sim)
│   ├── eval/                                  # CPCV, uniqueness weights, LightGBM, DSR/PBO, bootstrap
│   ├── run_gate1a.py                          # Gate 1a CLI & stress-matrix runner
│   ├── run_phase2a.py                         # Phase 2a perpetual futures CLI runner
│   └── report_charts.py                       # Reproducible visual chart & CSV report generator
├── tests/                                     # 74 unit & E2E verification tests
├── CITATION.cff                               # GitHub citation metadata
├── pyproject.toml                             # Python 3.12 project & PyPI metadata
└── LICENSE                                    # MIT License (Anand Kumar)
```

---

## License & Disclaimer

Released under the [MIT License](LICENSE) — Copyright (c) 2026 **Anand Kumar**.  
This repository is **purely quantitative software engineering and statistical backtesting research**. Nothing herein constitutes financial, investment, legal, or tax advice.
