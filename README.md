# High-Freq Crypto: Falsification-First Quantitative Research & Continuous-Barrier Backtesting Engine

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/badge/uv-managed-6e40c9.svg)](https://docs.astral.sh/uv/)
[![Tests](https://github.com/anandX1/high-freq-crypto-/actions/workflows/tests.yml/badge.svg)](https://github.com/anandX1/high-freq-crypto-/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Methodology](https://img.shields.io/badge/validation-CPCV%20%2B%20DSR%20%2B%20PBO-informational.svg)](docs/RESEARCH_METHODOLOGY.md)

Open-source quantitative finance research framework by **Anand Kumar** for **leakage-free cryptocurrency backtesting, 1-second continuous-barrier path simulation, and rigorous strategy falsification** using **Polars**, **Numba**, **Pandera**, **LightGBM**, and **Binance Vision** historical market archives.

> **Research Integrity First:** Most public trading bots optimize parameters until backtests look profitable. This repository enforces a **pre-registered falsification gate** (`CPCV`, sample uniqueness $N_{\text{eff}}$, `Deflated Sharpe Ratio`, `Probability of Backtest Overfitting`, and stationary block bootstrap lower bounds). In our Gate 1a pilot on **`23.67M` 1-second BTCUSDT bars (`2025-12`–`2026-08`)**, the engine cleanly rejected a negative-EV leveraged barrier-betting venue (`KILL_OR_PIVOT_EXCHANGE`) before a single dollar of live capital was risked.

---

## Key Capabilities & Engineering Highlights

- **Streaming Binance Vision ETL (`polars` + `pandera`):** Streams Spot `1s`/`1m` klines, USD-M Futures `1m` klines, 8h `fundingRate`, and 5m `daily/metrics` (open interest & positioning ratios) directly into ZSTD-compressed Parquet without keeping gigabytes of raw CSV/ZIPs on disk.
- **Jan-2025 Microsecond Epoch Fix:** Automatically normalizes mixed 13-digit millisecond and post-`2025-01-01` 16-digit microsecond Binance Spot timestamps to canonical UTC `ts_ms`.
- **Zero-Leakage Point-in-Time Features:** Enforces bar-close + feed-latency watermarks (`close_ts_ms + 1 + 500ms`), strict `LOCF <= 30m` staleness masking on 5m open interest, and same-UTC-hour trailing 30-day normalization on volume shocks (`volume_shock_5m`).
- **Horizon-Scaled CUSUM Event Sampling:** Volatility-normalized two-sided CUSUM ($h_t = c \cdot \sigma_{24\text{h},1\text{m}} \cdot \sqrt{H / 5}$) with per-side non-overlapping cooldowns and López de Prado sample-uniqueness weights ($N_{\text{eff}}$).
- **Numba `@njit` 1-Second Continuous-Barrier Simulator:** Models path-dependent liquidation/Bust knockouts, same-second Bust-first collision rules, Auto-TP vs. Manual-Close human reaction delays (`Lognormal(p50=2.5s, p95=6.0s)` + exit-miss probability), entry/exit slippage inside leverage $L^*$, additive vs. deducted fee structures, and multi-regime post-tax EV.
- **Anti-Overfitting Statistical Suite:** `C(6,2) = 15`-path **Combinatorial Purged Cross-Validation (CPCV)** with overlap purging & embargo, fold-internal calibrated 3-class `LightGBM`, **Politis–Romano stationary block bootstrap**, **DSR**, **PBO**, and an append-only JSONL trial ledger (`reports/trial_ledger.jsonl`).

---

## Architecture Pipeline

```mermaid
flowchart TD
    BV["Binance Vision Archive (BTCUSDT Spot 1s/1m, Futures 1m, Funding, 5m OI)"] --> STREAM["Streaming ZIP -> ZSTD Parquet + SHA-256 Checksum + Spot us->ms Normalizer"]
    STREAM --> PAN["Batch Pandera Schema & Monotonicity Validation"]
    PAN --> FE["Point-in-Time Watermarked 8-Feature Builder (Same-Hour Diurnal Volume Shock)"]
    FE --> CUSUM["Horizon-Scaled CUSUM Event Sampler + Per-Side Cooldown"]
    CUSUM --> SIM["Numba @njit 1s Continuous-Barrier Simulator (L*, Latency, Basis Stress, Tax)"]
    SIM --> CV["Purged CPCV + 3-Class Calibrated LightGBM + Uniqueness Weights"]
    CV --> STATS["Stationary Block Bootstrap p05 + DSR + PBO + Append-Only Trial Ledger"]
    STATS -->|"Pass Holdout & Lower-Bound EV > 0"| NEXT["Expand to Multi-Asset Pooled Validation"]
    STATS -->|"Fail Gate (Current Empirical Result)"| PIVOT["Kill House-Banked Venue -> Pivot to Maker-Fee API Futures Exchange"]
```

---

## Gate 1a Empirical Pilot Summary (`BTCUSDT`, `30m`, `+200%`)

Full methodology and derivations live in [docs/RESEARCH_METHODOLOGY.md](docs/RESEARCH_METHODOLOGY.md) and raw output in [reports/gate1a_summary.md](reports/gate1a_summary.md).

- **Training Window Evaluated:** `2025-12` through `2026-08` (`23,673,600` Spot `1s` rows, `394,560` `1m` bars, `822` funding points, `78,912` OI snapshots). Final 3 months (`2026-09`–`2026-11`) remained strictly locked untouched.
- **Events & Sample Power:** `8,448` CUSUM triggers (`mean spacing = 46.5 min`, `median L* = 99x`), **$N_{\text{eff}} = 7,315.0$**.
- **Spot-vs-Futures `1m` p95 Basis Stress:** `6.76 bps`.
- **Verdict:** **`KILL_OR_PIVOT_EXCHANGE`** (`DSR = 0.000`, `PBO = 1.000`, `BSS = -0.0034` to `-0.0168`, `Target Recall = 0.000`, unfiltered stake EV `-11.01%` to `-13.35%`).

> **Core Takeaway:** Public medium-horizon breakout, funding, and open-interest features cannot overcome `1%` stake entry fees + `>=10%` profit skims + Bust knockouts + human click latency on house-banked leveraged barrier contracts. The next research iteration applies this zero-leakage stack to order-book perpetual futures exchanges with maker-fee execution.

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

# 3. Run the automated test suite (strict zero-warning mode)
uv run pytest -W error -v

# 4. Run Gate 1a live historical pilot (streams Binance Vision months 1..9 to ./data)
uv run python -m moon_copilot.run_gate1a --end-month 2026-11
```

*(Note on Windows: `moon_copilot/__init__.py` automatically sets `NUMBA_THREADING_LAYER=workqueue` before importing `numba` to avoid Python 3.12 Windows threading deadlocks.)*

---

## Repository Structure

```text
├── .github/                                   # CI workflow, issue forms & PR template
├── CONTRIBUTING.md                            # Development setup and contribution guide
├── docs/
│   ├── RESEARCH_METHODOLOGY.md                # Mathematical model, anti-leakage & Gate 1a paper
│   └── superpowers/                           # Pre-build architecture specs & TDD execution plan
├── reports/
│   ├── gate1a_summary.md                      # Empirical Gate 1a output report
│   └── trial_ledger.jsonl                     # Append-only multiple-testing audit log
├── src/moon_copilot/
│   ├── config.py                              # Locked Gate 1a bounds & holdout date guard
│   ├── data/                                  # Streaming Binance Vision downloader & Pandera schemas
│   ├── features/                              # Point-in-time 8-feature builder & CUSUM sampler
│   ├── sim/                                   # Numba @njit 1s continuous-barrier contract simulator
│   ├── eval/                                  # CPCV, uniqueness weights, LightGBM, DSR/PBO, bootstrap
│   └── run_gate1a.py                          # CLI & stress-matrix orchestrator
├── tests/                                     # Unit & E2E verification tests
├── pyproject.toml                             # Python 3.12 project & PyPI metadata
└── LICENSE                                    # MIT License (Anand Kumar)
```

---

## Contributing

Contributions that improve correctness, reproducibility, documentation, or research rigor are welcome. You do not need to be a quant researcher to help: tests, bug reports, clearer explanations, and better setup instructions are valuable too.

Start with the [contributor guide](CONTRIBUTING.md). Please keep changes focused and reproducible, and do not include private credentials or large raw market-data files in issues or pull requests.

This project is a research and backtesting framework, not a live trading bot or a promise of investment performance. Strategy results and statistical methods should be treated as hypotheses to scrutinize, not recommendations.

## License & Disclaimer

Released under the [MIT License](LICENSE) — Copyright (c) 2026 **Anand Kumar**.  
This repository is **purely quantitative software engineering and statistical backtesting research**. Nothing herein constitutes financial, investment, legal, or tax advice.
