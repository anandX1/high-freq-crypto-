# Gate 1a Pilot Implementation Plan (BTCUSDT 30m +200%)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and test the Gate 1a historical falsification harness (`BTCUSDT`, `30m` horizon, `+200%` target, `k = 3.0`, months 1–9 only) to prove or kill the Moon.com convexity hypothesis before touching Gate 1b, live WebSockets, or a HUD.

**Architecture:** Stream Binance Vision archives (Spot `1s`/`1m`, Futures `1m`, `fundingRate`, `daily/metrics`) into normalized Parquet files with strict point-in-time watermarks, sample directional candidates via horizon-scaled CUSUM, simulate Moon.com's continuous-barrier contract using a fast `numba` `@njit` 1s path simulator (Variants A/B, `d_entry`/`d_exit`, Auto-TP & Manual Close + exit miss, basis stress), and evaluate 3-class `LightGBM` + CPCV + stationary block bootstrap + DSR/PBO strictly on months 1–9 while keeping months 10–12 locked.

**Tech Stack:** Python `3.12` (`uv`), `polars`, `duckdb`, `pyarrow`, `pandera[polars]`, `numpy`, `scipy`, `numba>=0.60.0` (`NUMBA_THREADING_LAYER=workqueue`), `lightgbm`, `scikit-learn`, `httpx`, `pytest`.

**Spec:** [2026-12-12-crypto-directional-copilot-v1-design.md](file:///F:/moon%20tools/docs/superpowers/specs/2026-12-12-crypto-directional-copilot-v1-design.md) (`v1.2`)

## Global Constraints

- Windows x86_64 environment with `uv`-managed `.venv` on Python `3.12` (system Python `3.11` untouched).
- Shell commands run cleanly in Windows `cmd.exe` / PowerShell (`uv run ...`, `set NUMBA_THREADING_LAYER=workqueue` / `os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")` before importing `numba`).
- Gate 1a scope strictly locked to `BTCUSDT`, `HORIZON_MIN = 30`, `TARGET_G = 2.0`, `LEVERAGE_K = 3.0`, and **months 1–9 only** (months 10–12 must be rejected at config/loader level).
- No `vectorbt`, no `nautilus_trader`, no `arcticdb`, no `chronos-forecasting`, no live WebSockets, no HUD, no Chrome extension.
- Locked 8-feature budget (`rv_ratio_5m_60m`, `atr_pct_rank_24h`, `ema_slope_15m_aligned`, `signed_vol_imb_5m_aligned`, `volume_shock_5m`, `perp_spot_basis_bps_aligned`, `funding_rate_z30d_aligned`, `oi_change_15m_pct`).
- Every tested configuration must append a record to `reports/trial_ledger.jsonl` (Gate 1a counts as Trial #1).

## Review Focus

1. **Binance Spot Jan-2025 Microsecond Epoch Transition:** Spot klines before `2025-01-01` use 13-digit milliseconds while `>= 2025-01-01` use 16-digit microseconds; mixing them in one pull corrupts sorting unless normalized per-row/file (pinned by mixed-epoch test in Task 2).
2. **Missing/Gapped `daily/metrics` Archives & Stale LOCF Limits:** Missing daily metrics files or `>30m` outages must LOCF only up to `30m` (`1_800_000 ms`) and produce `NaN` beyond `30m`, never forward-filling across multi-day gaps or leaking future files (pinned by gap + future-file test in Task 3).
3. **Zero-Variance / Flat-Price Windows in $L^*$ & Z-Scores:** Illiquid or flat 1m windows where $\sigma_{\text{safe}} == 0$ or rolling volume std `== 0` must produce `0` (`NO-TRADE`) for $L^*$ and safe finite `0.0` z-scores rather than `inf`/`NaN` (pinned by zero-vol edge test in Task 3).
4. **Same-Second Bust-Before-Target & Manual-Exit-Bust Collisions:** If a single 1s candle touches both $+G$ and Bust, or $+G$ triggers and Bust occurs during $\Delta_{\text{exit}}$ before manual close lands, outcome and PnL must resolve deterministically to `Bust` (pinned by collision tests in Task 4).
5. **CPCV Purge/Embargo Across Overlapping 30m Labels & Sparse Folds:** Purging must drop every training event whose `[t_entry_ms, t_exit_ms]` overlaps a test fold boundary, and calibration must survive low-count folds gracefully without crashing or leaking test labels (pinned by purge-overlap & sparse-fold test in Task 5).

---

### Task 1: Project Environment, `pyproject.toml`, and Locked Gate 1a Config

**Files:**
- Create: `pyproject.toml`
- Create: `src/moon_copilot/__init__.py`
- Create: `src/moon_copilot/config.py`
- Create: `tests/test_config.py`

**Interfaces:**
- Produces:
  - `Gate1aConfig` dataclass in `moon_copilot.config` with `symbol`, `horizon_min`, `target_g`, `leverage_k`, `min_leverage`, `max_leverage`, `fee_open`, `cusum_c`, `train_start_ms`, `train_end_ms`, `holdout_start_ms`, `holdout_end_ms`, `data_dir`, `reports_dir`, and `validate_holdout_lock(max_ts_ms: int) -> None`.
  - `LOCKED_FEATURES: tuple[str, ...]` (exact 8 feature names).

- [ ] **Step 1: Create `pyproject.toml` and minimal package stub**

Create `pyproject.toml`:
```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "moon-copilot"
version = "0.1.0"
description = "Gate 1a historical falsification harness for crypto directional forecasting"
requires-python = ">=3.12,<3.13"
dependencies = [
    "duckdb>=1.1.0",
    "httpx>=0.27.0",
    "lightgbm>=4.5.0",
    "numba>=0.60.0",
    "numpy>=1.26.4,<2.2.0",
    "pandera[polars]>=0.20.4",
    "polars>=1.10.0",
    "pyarrow>=17.0.0",
    "scikit-learn>=1.5.0",
    "scipy>=1.14.0",
]

[dependency-groups]
dev = [
    "pytest>=8.3.0",
]

[tool.hatch.build.targets.wheel]
packages = ["src/moon_copilot"]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
```

Create `src/moon_copilot/__init__.py`:
```python
"""Moon Co-Pilot Gate 1 falsification package."""
import os

# Avoid Windows Numba threading deadlocks on Python 3.12 before numba is imported.
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
```

- [ ] **Step 2: Provision `.venv` with `uv` (Python 3.12) and verify `numba` Windows smoke test**

Run: `cmd /c "uv venv --python 3.12 .venv && uv sync --dev && uv run python -c \"import moon_copilot, numba, lightgbm, polars, duckdb, pandera; print('OK', numba.__version__, numba.config.THREADING_LAYER)\""`
Expected: Prints `OK <version> workqueue` with exit code 0.

- [ ] **Step 3: Write failing test for `Gate1aConfig` and holdout lock enforcement**

Create `tests/test_config.py`:
```python
from datetime import datetime, timezone
import pytest

from moon_copilot.config import Gate1aConfig, LOCKED_FEATURES


def test_locked_feature_budget_has_exact_eight_names():
    assert LOCKED_FEATURES == (
        "rv_ratio_5m_60m",
        "atr_pct_rank_24h",
        "ema_slope_15m_aligned",
        "signed_vol_imb_5m_aligned",
        "volume_shock_5m",
        "perp_spot_basis_bps_aligned",
        "funding_rate_z30d_aligned",
        "oi_change_15m_pct",
    )


def test_holdout_lock_rejects_timestamps_in_final_three_months():
    cfg = Gate1aConfig.default_12m_window(
        end_month="2026-11",
    )
    # Last month of 9-month train window is 2026-08; holdout starts 2026-09-01 UTC
    sept_1_ms = int(datetime(2026, 9, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    aug_31_last_ms = sept_1_ms - 1

    cfg.validate_holdout_lock(aug_31_last_ms)
    with pytest.raises(ValueError, match="Holdout lock violated"):
        cfg.validate_holdout_lock(sept_1_ms)
```

- [ ] **Step 4: Run failing test**

Run: `cmd /c "uv run pytest tests/test_config.py -v"`
Expected: FAIL with `ModuleNotFoundError: No module named 'moon_copilot.config'`.

- [ ] **Step 5: Implement `src/moon_copilot/config.py`**

Create `src/moon_copilot/config.py`:
```python
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

LOCKED_FEATURES: tuple[str, ...] = (
    "rv_ratio_5m_60m",
    "atr_pct_rank_24h",
    "ema_slope_15m_aligned",
    "signed_vol_imb_5m_aligned",
    "volume_shock_5m",
    "perp_spot_basis_bps_aligned",
    "funding_rate_z30d_aligned",
    "oi_change_15m_pct",
)


def _add_months(year: int, month: int, delta: int) -> tuple[int, int]:
    total = year * 12 + (month - 1) + delta
    return total // 12, (total % 12) + 1


def _month_start_ms(year: int, month: int) -> int:
    return int(datetime(year, month, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)


@dataclass(frozen=True)
class Gate1aConfig:
    symbol: str
    horizon_min: int
    target_g: float
    leverage_k: float
    min_leverage: int
    max_leverage: int
    fee_open: float
    cusum_c: float
    train_months: tuple[str, ...]
    holdout_months: tuple[str, ...]
    train_start_ms: int
    holdout_start_ms: int
    holdout_end_ms: int
    data_dir: Path
    reports_dir: Path
    feed_latency_ms: int = 500
    oi_ingest_margin_ms: int = 10_000
    oi_max_stale_ms: int = 1_800_000

    @classmethod
    def default_12m_window(
        cls,
        end_month: str = "2026-11",
        data_dir: Path = Path("data"),
        reports_dir: Path = Path("reports"),
    ) -> "Gate1aConfig":
        end_y, end_m = (int(x) for x in end_month.split("-"))
        months: list[str] = []
        for offset in range(-11, 1):
            y, m = _add_months(end_y, end_m, offset)
            months.append(f"{y:04d}-{m:02d}")
        train_months = tuple(months[:9])
        holdout_months = tuple(months[9:])

        ty, tm = (int(x) for x in train_months[0].split("-"))
        hy, hm = (int(x) for x in holdout_months[0].split("-"))
        ey, em = _add_months(end_y, end_m, 1)

        return cls(
            symbol="BTCUSDT",
            horizon_min=30,
            target_g=2.0,
            leverage_k=3.0,
            min_leverage=5,
            max_leverage=100,
            fee_open=0.01,
            cusum_c=2.5,
            train_months=train_months,
            holdout_months=holdout_months,
            train_start_ms=_month_start_ms(ty, tm),
            holdout_start_ms=_month_start_ms(hy, hm),
            holdout_end_ms=_month_start_ms(ey, em),
            data_dir=data_dir,
            reports_dir=reports_dir,
        )

    def validate_holdout_lock(self, max_ts_ms: int) -> None:
        if max_ts_ms >= self.holdout_start_ms:
            raise ValueError(
                f"Holdout lock violated: timestamp {max_ts_ms} >= holdout_start_ms {self.holdout_start_ms}"
            )
```

- [ ] **Step 6: Run tests and commit**

Run: `cmd /c "uv run pytest tests/test_config.py -v"`
Expected: PASS (`2 passed`).

Run: `cmd /c 'git add pyproject.toml uv.lock src/moon_copilot/__init__.py src/moon_copilot/config.py tests/test_config.py && git commit -m "feat: add uv Python 3.12 setup and Gate 1a config with holdout lock"'`

---

### Task 2: Binance Vision Streaming Downloader, Unit Normalizer & Batch Pandera Validation

**Files:**
- Create: `src/moon_copilot/data/__init__.py`
- Create: `src/moon_copilot/data/schemas.py`
- Create: `src/moon_copilot/data/downloader.py`
- Test: `tests/test_data_downloader.py`

**Interfaces:**
- Produces:
  - `normalize_timestamp_to_ms(raw_ts: pl.Expr) -> pl.Expr` (converts `> 1e14` microseconds to milliseconds cleanly).
  - `validate_spot_1s_df(df: pl.DataFrame) -> pl.DataFrame`, `validate_kline_1m_df(df: pl.DataFrame) -> pl.DataFrame`, `validate_funding_df(df: pl.DataFrame) -> pl.DataFrame`, `validate_metrics_df(df: pl.DataFrame) -> pl.DataFrame` in `moon_copilot.data.schemas`.
  - `stream_zip_csv_to_parquet(zip_bytes: bytes, parser_fn, out_path: Path) -> int` and `BinanceVisionDownloader` in `moon_copilot.data.downloader` (downloads monthly Spot `1s`, Spot `1m`, Futures `1m`, Futures `fundingRate`, and daily Futures `metrics` for `cfg.train_months`, writes `data/manifest.json`, logs missing daily metrics files).

- [ ] **Step 1: Write failing tests for mixed ms/us normalization, streaming zip-to-Parquet, and Pandera schemas**

Create `tests/test_data_downloader.py`:
```python
import io
import zipfile
from pathlib import Path

import polars as pl
import pandera.errors
import pytest

from moon_copilot.data.schemas import (
    normalize_timestamp_to_ms,
    validate_spot_1s_df,
    validate_metrics_df,
)
from moon_copilot.data.downloader import (
    parse_spot_1s_csv_bytes,
    parse_futures_metrics_csv_bytes,
    stream_zip_to_parquet,
)


def _make_zip_bytes(filename: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(filename, text)
    return buf.getvalue()


def test_mixed_ms_and_us_timestamps_normalize_to_ms():
    # 2024-12-31 23:59:59 in ms (13 digits) and 2025-01-01 00:00:00 in us (16 digits)
    df = pl.DataFrame({"raw_ts": [1735689599000, 1735689600000000]})
    out = df.select(normalize_timestamp_to_ms(pl.col("raw_ts")).alias("ts_ms"))
    assert out["ts_ms"].to_list() == [1735689599000, 1735689600000]


def test_stream_spot_1s_zip_drops_extra_columns_and_validates(tmp_path: Path):
    csv_text = (
        "1735689599000,90000.0,90010.0,89990.0,90005.0,1.5,1735689599999,135000.0,12,0.8,72000.0,0\n"
        "1735689600000000,90005.0,90020.0,90000.0,90015.0,2.0,1735689600999999,180000.0,15,1.1,99000.0,0\n"
    )
    zbytes = _make_zip_bytes("BTCUSDT-1s-2025-01.csv", csv_text)
    out_pq = tmp_path / "spot_1s.parquet"

    rows = stream_zip_to_parquet(zbytes, parse_spot_1s_csv_bytes, out_pq)
    assert rows == 2
    loaded = pl.read_parquet(out_pq)
    assert loaded.columns == ["ts_ms", "open", "high", "low", "close"]
    assert loaded["ts_ms"].to_list() == [1735689599000, 1735689600000]
    validate_spot_1s_df(loaded)


def test_pandera_rejects_inverted_ohlc_and_non_monotonic_ts():
    bad_df = pl.DataFrame(
        {
            "ts_ms": [2000, 1000],
            "open": [100.0, 100.0],
            "high": [99.0, 101.0],
            "low": [100.0, 99.0],
            "close": [100.0, 100.0],
        }
    )
    with pytest.raises(pandera.errors.SchemaError):
        validate_spot_1s_df(bad_df)


def test_metrics_parser_applies_5m_plus_10s_availability_watermark():
    csv_text = (
        "create_time,symbol,sum_open_interest,sum_open_interest_value,"
        "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
        "count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
        "2026-01-01 00:00:00,BTCUSDT,80000.0,7200000000.0,1.2,1.1,1.3,0.95\n"
    )
    df = parse_futures_metrics_csv_bytes(csv_text.encode("utf-8"), ingest_margin_ms=10_000)
    validate_metrics_df(df)
    # 2026-01-01 00:00:00 = 1767225600000 ms; available at +5m (300_000) +10s (10_000)
    assert df["ts_ms"][0] == 1767225600000
    assert df["available_ts_ms"][0] == 1767225600000 + 310_000
```

- [ ] **Step 2: Run failing tests**

Run: `cmd /c "uv run pytest tests/test_data_downloader.py -v"`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/moon_copilot/data/__init__.py` and `src/moon_copilot/data/schemas.py`**

Create `src/moon_copilot/data/__init__.py`:
```python
"""Binance Vision data ingestion and validation modules."""
```

Create `src/moon_copilot/data/schemas.py`:
```python
from __future__ import annotations

import pandera.polars as pa
import polars as pl


def normalize_timestamp_to_ms(raw_ts: pl.Expr) -> pl.Expr:
    """Convert mixed Binance Spot millisecond (13-digit) and post-2025 microsecond (16-digit) timestamps to ms."""
    ts_i64 = raw_ts.cast(pl.Int64)
    return pl.when(ts_i64 > 100_000_000_000_000).then(ts_i64 // 1000).otherwise(ts_i64)


def _check_strictly_increasing(df: pl.DataFrame) -> bool:
    if df.height <= 1:
        return True
    return bool((df["ts_ms"].diff().drop_nulls() > 0).all())


SPOT_1S_SCHEMA = pa.DataFrameSchema(
    {
        "ts_ms": pa.Column(int, nullable=False),
        "open": pa.Column(float, pa.Check.gt(0.0), nullable=False),
        "high": pa.Column(float, pa.Check.gt(0.0), nullable=False),
        "low": pa.Column(float, pa.Check.gt(0.0), nullable=False),
        "close": pa.Column(float, pa.Check.gt(0.0), nullable=False),
    },
    checks=[
        pa.Check(lambda df: _check_strictly_increasing(df), name="monotonic_ts_ms"),
        pa.Check(lambda df: bool((df["high"] >= df["low"]).all()), name="high_ge_low"),
    ],
    strict=True,
)

KLINE_1M_SCHEMA = pa.DataFrameSchema(
    {
        "ts_ms": pa.Column(int, nullable=False),
        "close_ts_ms": pa.Column(int, nullable=False),
        "open": pa.Column(float, pa.Check.gt(0.0), nullable=False),
        "high": pa.Column(float, pa.Check.gt(0.0), nullable=False),
        "low": pa.Column(float, pa.Check.gt(0.0), nullable=False),
        "close": pa.Column(float, pa.Check.gt(0.0), nullable=False),
        "volume": pa.Column(float, pa.Check.ge(0.0), nullable=False),
        "taker_buy_base_vol": pa.Column(float, pa.Check.ge(0.0), nullable=False),
    },
    checks=[
        pa.Check(lambda df: _check_strictly_increasing(df), name="monotonic_ts_ms"),
        pa.Check(lambda df: bool((df["high"] >= df["low"]).all()), name="high_ge_low"),
    ],
    strict=True,
)

FUNDING_SCHEMA = pa.DataFrameSchema(
    {
        "ts_ms": pa.Column(int, nullable=False),
        "funding_rate": pa.Column(float, nullable=False),
    },
    checks=[pa.Check(lambda df: _check_strictly_increasing(df), name="monotonic_ts_ms")],
    strict=True,
)

METRICS_SCHEMA = pa.DataFrameSchema(
    {
        "ts_ms": pa.Column(int, nullable=False),
        "available_ts_ms": pa.Column(int, nullable=False),
        "sum_open_interest": pa.Column(float, pa.Check.ge(0.0), nullable=False),
    },
    checks=[
        pa.Check(lambda df: _check_strictly_increasing(df), name="monotonic_ts_ms"),
        pa.Check(lambda df: bool((df["available_ts_ms"] > df["ts_ms"]).all()), name="watermark_gt_ts"),
    ],
    strict=True,
)


def validate_spot_1s_df(df: pl.DataFrame) -> pl.DataFrame:
    return SPOT_1S_SCHEMA.validate(df)


def validate_kline_1m_df(df: pl.DataFrame) -> pl.DataFrame:
    return KLINE_1M_SCHEMA.validate(df)


def validate_funding_df(df: pl.DataFrame) -> pl.DataFrame:
    return FUNDING_SCHEMA.validate(df)


def validate_metrics_df(df: pl.DataFrame) -> pl.DataFrame:
    return METRICS_SCHEMA.validate(df)
```

- [ ] **Step 4: Implement `src/moon_copilot/data/downloader.py`**

Create `src/moon_copilot/data/downloader.py`:
```python
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from calendar import monthrange
from pathlib import Path
from typing import Callable

import httpx
import polars as pl

from moon_copilot.config import Gate1aConfig
from moon_copilot.data.schemas import (
    normalize_timestamp_to_ms,
    validate_funding_df,
    validate_kline_1m_df,
    validate_metrics_df,
    validate_spot_1s_df,
)

BASE_URL = "https://data.binance.vision/data"
_KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_vol", "trades", "taker_buy_base_vol",
    "taker_buy_quote_vol", "ignore",
]


def _csv_has_header(raw_bytes: bytes, first_token: str) -> bool:
    first_line = raw_bytes.splitlines()[0].decode("utf-8", errors="ignore")
    return first_line.lower().startswith(first_token.lower())


def parse_spot_1s_csv_bytes(raw_bytes: bytes) -> pl.DataFrame:
    has_header = _csv_has_header(raw_bytes, "open_time")
    df = pl.read_csv(
        raw_bytes,
        has_header=has_header,
        new_columns=_KLINE_COLS if not has_header else None,
        columns=[0, 1, 2, 3, 4],
        schema_overrides={
            "open_time": pl.Int64,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
        },
    )
    if has_header:
        df = df.select(["open_time", "open", "high", "low", "close"])
    out = (
        df.select(
            normalize_timestamp_to_ms(pl.col("open_time")).alias("ts_ms"),
            pl.col("open").cast(pl.Float64),
            pl.col("high").cast(pl.Float64),
            pl.col("low").cast(pl.Float64),
            pl.col("close").cast(pl.Float64),
        )
        .unique(subset=["ts_ms"], keep="last")
        .sort("ts_ms")
    )
    return validate_spot_1s_df(out)


def parse_kline_1m_csv_bytes(raw_bytes: bytes) -> pl.DataFrame:
    has_header = _csv_has_header(raw_bytes, "open_time")
    df = pl.read_csv(
        raw_bytes,
        has_header=has_header,
        new_columns=_KLINE_COLS if not has_header else None,
    )
    out = (
        df.select(
            normalize_timestamp_to_ms(pl.col("open_time")).alias("ts_ms"),
            normalize_timestamp_to_ms(pl.col("close_time")).alias("close_ts_ms"),
            pl.col("open").cast(pl.Float64),
            pl.col("high").cast(pl.Float64),
            pl.col("low").cast(pl.Float64),
            pl.col("close").cast(pl.Float64),
            pl.col("volume").cast(pl.Float64),
            pl.col("taker_buy_base_vol").cast(pl.Float64),
        )
        .unique(subset=["ts_ms"], keep="last")
        .sort("ts_ms")
    )
    return validate_kline_1m_df(out)


def parse_funding_csv_bytes(raw_bytes: bytes) -> pl.DataFrame:
    has_header = _csv_has_header(raw_bytes, "calc_time")
    df = pl.read_csv(
        raw_bytes,
        has_header=has_header,
        new_columns=["calc_time", "funding_interval_hours", "last_funding_rate"] if not has_header else None,
    )
    out = (
        df.select(
            normalize_timestamp_to_ms(pl.col("calc_time")).alias("ts_ms"),
            pl.col("last_funding_rate").cast(pl.Float64).alias("funding_rate"),
        )
        .unique(subset=["ts_ms"], keep="last")
        .sort("ts_ms")
    )
    return validate_funding_df(out)


def parse_futures_metrics_csv_bytes(raw_bytes: bytes, ingest_margin_ms: int = 10_000) -> pl.DataFrame:
    df = pl.read_csv(raw_bytes, has_header=True)
    out = (
        df.with_columns(
            pl.col("create_time")
            .str.strptime(pl.Datetime("ms", time_zone="UTC"), "%Y-%m-%d %H:%M:%S")
            .dt.epoch("ms")
            .cast(pl.Int64)
            .alias("ts_ms")
        )
        .select(
            pl.col("ts_ms"),
            (pl.col("ts_ms") + 300_000 + ingest_margin_ms).alias("available_ts_ms"),
            pl.col("sum_open_interest").cast(pl.Float64),
        )
        .unique(subset=["ts_ms"], keep="last")
        .sort("ts_ms")
    )
    return validate_metrics_df(out)


def stream_zip_to_parquet(
    zip_bytes: bytes,
    parser_fn: Callable[[bytes], pl.DataFrame],
    out_path: Path,
) -> int:
    """Extract CSV inside a ZIP in memory, validate/transform, write compressed Parquet, return row count."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not csv_names:
            raise ValueError(f"No CSV found in archive for {out_path}")
        raw_csv = zf.read(csv_names[0])
    df = parser_fn(raw_csv)
    df.write_parquet(out_path, compression="zstd")
    return df.height


def _verify_checksum_if_present(client: httpx.Client, url: str, payload: bytes) -> None:
    cs_resp = client.get(f"{url}.CHECKSUM")
    if cs_resp.status_code == 200:
        expected_hex = cs_resp.text.strip().split()[0].lower()
        actual_hex = hashlib.sha256(payload).hexdigest().lower()
        if expected_hex != actual_hex:
            raise ValueError(f"Checksum mismatch for {url}: expected {expected_hex}, got {actual_hex}")


def download_gate1a_data(cfg: Gate1aConfig, timeout_s: float = 120.0) -> dict:
    """Download months 1..9 only (strictly skipping holdout months) and write manifest."""
    sym = cfg.symbol
    manifest: dict[str, object] = {
        "symbol": sym,
        "train_months": list(cfg.train_months),
        "locked_holdout_months": list(cfg.holdout_months),
        "missing_metrics_dates": [],
        "datasets": {},
    }

    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        for m in cfg.train_months:
            jobs = [
                ("spot_1s", f"{BASE_URL}/spot/monthly/klines/{sym}/1s/{sym}-1s-{m}.zip", parse_spot_1s_csv_bytes),
                ("spot_1m", f"{BASE_URL}/spot/monthly/klines/{sym}/1m/{sym}-1m-{m}.zip", parse_kline_1m_csv_bytes),
                ("futures_1m", f"{BASE_URL}/futures/um/monthly/klines/{sym}/1m/{sym}-1m-{m}.zip", parse_kline_1m_csv_bytes),
                ("funding", f"{BASE_URL}/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{m}.zip", parse_funding_csv_bytes),
            ]
            for ds_name, url, parser in jobs:
                out_pq = cfg.data_dir / ds_name / sym / f"{m}.parquet"
                if not out_pq.exists():
                    resp = client.get(url)
                    resp.raise_for_status()
                    _verify_checksum_if_present(client, url, resp.content)
                    rows = stream_zip_to_parquet(resp.content, parser, out_pq)
                else:
                    rows = pl.scan_parquet(out_pq).select(pl.len()).collect().item()
                manifest["datasets"].setdefault(ds_name, {})[m] = rows  # type: ignore[index]

            # Daily metrics for month m (missing days logged explicitly, never crashes)
            yr, mo = (int(x) for x in m.split("-"))
            _, days_in_month = monthrange(yr, mo)
            daily_frames: list[pl.DataFrame] = []
            metrics_pq = cfg.data_dir / "metrics" / sym / f"{m}.parquet"
            if not metrics_pq.exists():
                for d in range(1, days_in_month + 1):
                    date_str = f"{yr:04d}-{mo:02d}-{d:02d}"
                    url = f"{BASE_URL}/futures/um/daily/metrics/{sym}/{sym}-metrics-{date_str}.zip"
                    resp = client.get(url)
                    if resp.status_code == 404:
                        manifest["missing_metrics_dates"].append(date_str)  # type: ignore[union-attr]
                        continue
                    resp.raise_for_status()
                    _verify_checksum_if_present(client, url, resp.content)
                    with zipfile.ZipFile(io.BytesIO(resp.content), "r") as zf:
                        csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
                        daily_frames.append(
                            parse_futures_metrics_csv_bytes(zf.read(csv_name), cfg.oi_ingest_margin_ms)
                        )
                if daily_frames:
                    m_df = validate_metrics_df(
                        pl.concat(daily_frames).unique(subset=["ts_ms"], keep="last").sort("ts_ms")
                    )
                    metrics_pq.parent.mkdir(parents=True, exist_ok=True)
                    m_df.write_parquet(metrics_pq, compression="zstd")
                    manifest["datasets"].setdefault("metrics", {})[m] = m_df.height  # type: ignore[index]
            else:
                rows = pl.scan_parquet(metrics_pq).select(pl.len()).collect().item()
                manifest["datasets"].setdefault("metrics", {})[m] = rows  # type: ignore[index]

    manifest_path = cfg.data_dir / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
```

- [ ] **Step 5: Run tests and commit**

Run: `cmd /c "uv run pytest tests/test_data_downloader.py -v"`
Expected: PASS (`4 passed`).

Run: `cmd /c 'git add src/moon_copilot/data/__init__.py src/moon_copilot/data/schemas.py src/moon_copilot/data/downloader.py tests/test_data_downloader.py && git commit -m "feat: add streaming Binance Vision downloader with us/ms normalization and Pandera schemas"'`

---

### Task 3: Point-in-Time Watermarked 8-Feature Builder & Horizon-Scaled CUSUM Sampler

**Files:**
- Create: `src/moon_copilot/features/__init__.py`
- Create: `src/moon_copilot/features/pit_features.py`
- Create: `src/moon_copilot/features/cusum.py`
- Test: `tests/test_features_and_cusum.py`

**Interfaces:**
- Produces:
  - `build_1m_feature_panel(spot_1m: pl.DataFrame, futures_1m: pl.DataFrame, funding: pl.DataFrame, metrics: pl.DataFrame, horizon_min: int = 30, leverage_k: float = 3.0, min_leverage: int = 5, max_leverage: int = 100, feed_latency_ms: int = 500, oi_max_stale_ms: int = 1_800_000) -> pl.DataFrame`
    Returns 1m rows indexed by `decision_ts_ms` (`close_ts_ms + 1 + feed_latency_ms`), containing `ref_close`, `sigma_short`, `sigma_24h`, `sigma_safe`, `leverage_star`, and the 8 raw/base feature columns (`rv_ratio_5m_60m`, `atr_pct_rank_24h`, `ema_slope_15m`, `signed_vol_imb_5m`, `volume_shock_5m`, `perp_spot_basis_bps`, `funding_rate_z30d`, `oi_change_15m_pct`).
  - `sample_cusum_events(panel: pl.DataFrame, horizon_min: int = 30, cusum_c: float = 2.5, cooldown_min: int = 30) -> pl.DataFrame`
    Emits triggered events with `decision_ts_ms`, `side` (`+1` or `-1`), `leverage_star`, `ref_close`, the exact 8 `LOCKED_FEATURES` (applying `side` alignment to `ema_slope_15m`, `signed_vol_imb_5m`, `perp_spot_basis_bps`, `funding_rate_z30d`), and `mean_spacing_min`.

- [ ] **Step 1: Write failing tests covering causality, LOCF gap staleness, zero-vol `L*`, and horizon-scaled CUSUM cooldown**

Create `tests/test_features_and_cusum.py`:
```python
import numpy as np
import polars as pl
import pytest

from moon_copilot.config import LOCKED_FEATURES
from moon_copilot.features.pit_features import build_1m_feature_panel, compute_leverage_star
from moon_copilot.features.cusum import sample_cusum_events


def _synthetic_market_tables(n_mins: int = 3000, flat_tail_start: int | None = None):
    rng = np.random.default_rng(42)
    base_ms = 1_767_225_600_000  # 2026-01-01 00:00:00 UTC
    ts_ms = base_ms + np.arange(n_mins, dtype=np.int64) * 60_000
    close_ts_ms = ts_ms + 59_999

    rets = rng.normal(0.0, 0.0005, size=n_mins)
    if flat_tail_start is not None:
        rets[flat_tail_start:] = 0.0
    prices = 90_000.0 * np.exp(np.cumsum(rets))
    highs = prices * (1.0 + np.abs(rng.normal(0.0, 0.0002, size=n_mins)))
    lows = prices * (1.0 - np.abs(rng.normal(0.0, 0.0002, size=n_mins)))
    if flat_tail_start is not None:
        highs[flat_tail_start:] = prices[flat_tail_start:]
        lows[flat_tail_start:] = prices[flat_tail_start:]

    vol = rng.uniform(50.0, 200.0, size=n_mins)
    if flat_tail_start is not None:
        vol[flat_tail_start:] = 100.0
    tbuy = vol * rng.uniform(0.35, 0.65, size=n_mins)

    spot_1m = pl.DataFrame({
        "ts_ms": ts_ms, "close_ts_ms": close_ts_ms,
        "open": prices, "high": highs, "low": lows, "close": prices,
        "volume": vol, "taker_buy_base_vol": tbuy,
    })
    fut_1m = pl.DataFrame({
        "ts_ms": ts_ms, "close_ts_ms": close_ts_ms,
        "open": prices * 1.0003, "high": highs * 1.0003, "low": lows * 1.0003,
        "close": prices * 1.0003, "volume": vol * 1.5, "taker_buy_base_vol": tbuy * 1.5,
    })
    fund_ts = base_ms + np.arange(0, n_mins, 480, dtype=np.int64) * 60_000
    funding = pl.DataFrame({
        "ts_ms": fund_ts,
        "funding_rate": rng.normal(0.0001, 0.00005, size=len(fund_ts)),
    })
    met_ts = base_ms + np.arange(0, n_mins, 5, dtype=np.int64) * 60_000
    metrics = pl.DataFrame({
        "ts_ms": met_ts,
        "available_ts_ms": met_ts + 310_000,
        "sum_open_interest": 80_000.0 + np.cumsum(rng.normal(0.0, 50.0, size=len(met_ts))),
    })
    return spot_1m, fut_1m, funding, metrics


def test_leverage_star_no_clip_up_and_zero_vol_returns_no_trade():
    # High volatility -> raw leverage 3 < 5 -> must return 0 (NO-TRADE), NEVER 5
    assert compute_leverage_star(sigma_short=0.08, sigma_24h=0.09, k=3.0, min_lev=5, max_lev=100) == 0
    # Zero volatility -> safe NO-TRADE (0), no ZeroDivisionError
    assert compute_leverage_star(sigma_short=0.0, sigma_24h=0.0, k=3.0, min_lev=5, max_lev=100) == 0
    # Compressed short vol (0.001) but high 24h baseline (0.005) -> uses max = 0.005 -> floor(1/(3*0.005)) = 66
    assert compute_leverage_star(sigma_short=0.001, sigma_24h=0.005, k=3.0, min_lev=5, max_lev=100) == 66
    # Very low vol -> capped at 100
    assert compute_leverage_star(sigma_short=0.001, sigma_24h=0.001, k=3.0, min_lev=5, max_lev=100) == 100


def test_point_in_time_causality_is_invariant_to_future_perturbation():
    spot, fut, fund, met = _synthetic_market_tables(2400)
    panel_orig = build_1m_feature_panel(spot, fut, fund, met)

    probe_idx = 2000
    probe_ts = int(panel_orig["decision_ts_ms"][probe_idx])

    # Mutate all market bars strictly AFTER probe_ts
    spot_mut = spot.with_columns(
        pl.when(pl.col("ts_ms") > probe_ts).then(pl.col("close") * 2.0).otherwise(pl.col("close")).alias("close")
    )
    fut_mut = fut.with_columns(
        pl.when(pl.col("ts_ms") > probe_ts).then(pl.col("volume") * 50.0).otherwise(pl.col("volume")).alias("volume")
    )
    met_mut = met.with_columns(
        pl.when(pl.col("available_ts_ms") > probe_ts).then(pl.col("sum_open_interest") * 3.0).otherwise(pl.col("sum_open_interest")).alias("sum_open_interest")
    )
    panel_mut = build_1m_feature_panel(spot_mut, fut_mut, fund, met_mut)

    row_a = panel_orig.filter(pl.col("decision_ts_ms") == probe_ts)
    row_b = panel_mut.filter(pl.col("decision_ts_ms") == probe_ts)
    assert row_a.equals(row_b)


def test_oi_locf_marks_nan_past_30m_gap_and_zero_vol_handles_cleanly():
    spot, fut, fund, met = _synthetic_market_tables(2200, flat_tail_start=2100)
    # Remove 90 minutes of metrics around bar 1900..1990
    gap_start = int(spot["ts_ms"][1900])
    gap_end = int(spot["ts_ms"][1990])
    met_gapped = met.filter((pl.col("ts_ms") < gap_start) | (pl.col("ts_ms") > gap_end))

    panel = build_1m_feature_panel(spot, fut, fund, met_gapped, oi_max_stale_ms=1_800_000)
    stale_rows = panel.filter((pl.col("decision_ts_ms") >= gap_start + 2_400_000) & (pl.col("decision_ts_ms") <= gap_end))
    assert stale_rows["oi_change_15m_pct"].null_count() == stale_rows.height
    assert panel["leverage_star"][2180] >= 0  # flat tail does not crash


def test_cusum_enforces_cooldown_and_produces_all_locked_features():
    spot, fut, fund, met = _synthetic_market_tables(5000)
    panel = build_1m_feature_panel(spot, fut, fund, met)
    events = sample_cusum_events(panel, horizon_min=30, cusum_c=2.5, cooldown_min=30)

    assert events.height > 0
    for col in LOCKED_FEATURES:
        assert col in events.columns
    for side_val in (1, -1):
        sub = events.filter(pl.col("side") == side_val)
        if sub.height > 1:
            diffs_min = sub["decision_ts_ms"].diff().drop_nulls() / 60_000.0
            assert bool((diffs_min >= 30.0).all())
```

- [ ] **Step 2: Run failing tests**

Run: `cmd /c "uv run pytest tests/test_features_and_cusum.py -v"`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/moon_copilot/features/__init__.py` and `src/moon_copilot/features/pit_features.py`**

Create `src/moon_copilot/features/__init__.py`:
```python
"""Point-in-time feature builder and horizon-scaled CUSUM sampler."""
```

Create `src/moon_copilot/features/pit_features.py`:
```python
from __future__ import annotations

import math
import numpy as np
import polars as pl


def compute_leverage_star(
    sigma_short: float,
    sigma_24h: float,
    k: float = 3.0,
    min_lev: int = 5,
    max_lev: int = 100,
) -> int:
    """Return breakout-safe integer leverage L*, or 0 (NO-TRADE) if below min_lev or zero vol."""
    if not (math.isfinite(sigma_short) and math.isfinite(sigma_24h)):
        return 0
    sigma_safe = max(sigma_short, sigma_24h)
    if sigma_safe <= 0.0:
        return 0
    raw = math.floor(1.0 / (k * sigma_safe))
    if raw < min_lev:
        return 0
    return min(raw, max_lev)


def build_1m_feature_panel(
    spot_1m: pl.DataFrame,
    futures_1m: pl.DataFrame,
    funding: pl.DataFrame,
    metrics: pl.DataFrame,
    horizon_min: int = 30,
    leverage_k: float = 3.0,
    min_leverage: int = 5,
    max_leverage: int = 100,
    feed_latency_ms: int = 500,
    oi_max_stale_ms: int = 1_800_000,
) -> pl.DataFrame:
    """Build strictly point-in-time 1m panel indexed at decision_ts_ms = close_ts_ms + 1 + feed_latency_ms."""
    s = spot_1m.sort("ts_ms").with_columns(
        (pl.col("close_ts_ms") + 1 + feed_latency_ms).alias("decision_ts_ms"),
        (pl.col("close") / pl.col("close").shift(1)).log().alias("spot_ret_1m"),
        pl.max_horizontal(
            pl.col("high") - pl.col("low"),
            (pl.col("high") - pl.col("close").shift(1)).abs(),
            (pl.col("low") - pl.col("close").shift(1)).abs(),
        ).alias("true_range"),
    )

    short_win = max(60, 2 * horizon_min)
    scale_h = math.sqrt(horizon_min)

    s = s.with_columns(
        pl.col("spot_ret_1m").rolling_std(window_size=5).alias("rv_5m"),
        pl.col("spot_ret_1m").rolling_std(window_size=60).alias("rv_60m"),
        (pl.col("spot_ret_1m").rolling_std(window_size=short_win) * scale_h).alias("sigma_short"),
        (pl.col("spot_ret_1m").rolling_std(window_size=1440) * scale_h).alias("sigma_24h"),
        pl.col("spot_ret_1m").rolling_std(window_size=1440).alias("sigma_1m_24h"),
        (pl.col("true_range").rolling_mean(window_size=15) / pl.col("close")).alias("atr_15m_pct"),
        pl.col("close").ewm_mean(span=20 * 15, adjust=False).alias("ema_15m_proxy"),
    ).with_columns(
        pl.when(pl.col("rv_60m") > 0.0).then(pl.col("rv_5m") / pl.col("rv_60m")).otherwise(None).alias("rv_ratio_5m_60m"),
        ((pl.col("ema_15m_proxy") - pl.col("ema_15m_proxy").shift(45)) / pl.col("ema_15m_proxy").shift(45)).alias("ema_slope_15m"),
        (
            pl.col("atr_15m_pct").rolling_rank(window_size=1440) / 1440.0
        ).alias("atr_pct_rank_24h"),
    )

    f = futures_1m.sort("ts_ms").with_columns(
        (pl.col("close_ts_ms") + 1 + feed_latency_ms).alias("f_decision_ts_ms"),
        pl.col("volume").rolling_sum(window_size=5).alias("fut_vol_5m"),
        pl.col("taker_buy_base_vol").rolling_sum(window_size=5).alias("fut_tbuy_5m"),
        pl.from_epoch(pl.col("ts_ms"), time_unit="ms").dt.hour().alias("utc_hour"),
    ).with_columns(
        pl.when(pl.col("fut_vol_5m") > 0.0)
        .then((2.0 * pl.col("fut_tbuy_5m") - pl.col("fut_vol_5m")) / pl.col("fut_vol_5m"))
        .otherwise(0.0)
        .alias("signed_vol_imb_5m"),
        pl.col("fut_vol_5m").log1p().alias("log_vol_5m"),
    ).with_columns(
        # Same-UTC-hour rolling 30-day (30 days * 60 bars/hr = 1800 rows) log-volume z-score
        pl.col("log_vol_5m").rolling_mean(window_size=1800, min_samples=120).over("utc_hour").alias("_v_mean"),
        pl.col("log_vol_5m").rolling_std(window_size=1800, min_samples=120).over("utc_hour").alias("_v_std"),
    ).with_columns(
        pl.when(pl.col("_v_std") > 1e-9)
        .then((pl.col("log_vol_5m") - pl.col("_v_mean")) / pl.col("_v_std"))
        .otherwise(0.0)
        .alias("volume_shock_5m")
    ).select([
        pl.col("f_decision_ts_ms"),
        pl.col("close").alias("fut_close"),
        "signed_vol_imb_5m",
        "volume_shock_5m",
    ])

    merged = s.join_asof(
        f,
        left_on="decision_ts_ms",
        right_on="f_decision_ts_ms",
        strategy="backward",
        tolerance=120_000,
    ).with_columns(
        ((pl.col("fut_close") - pl.col("close")) / pl.col("close") * 10_000.0).alias("perp_spot_basis_bps")
    )

    # Funding rate z-score over 30 days (90 8-hour settlements), available strictly at ts_ms + feed_latency_ms
    fund = funding.sort("ts_ms").with_columns(
        (pl.col("ts_ms") + feed_latency_ms).alias("fund_avail_ms"),
        pl.col("funding_rate").rolling_mean(window_size=90, min_samples=20).alias("_f_mean"),
        pl.col("funding_rate").rolling_std(window_size=90, min_samples=20).alias("_f_std"),
    ).with_columns(
        pl.when(pl.col("_f_std") > 1e-12)
        .then((pl.col("funding_rate") - pl.col("_f_mean")) / pl.col("_f_std"))
        .otherwise(0.0)
        .alias("funding_rate_z30d")
    ).select(["fund_avail_ms", "funding_rate_z30d"])

    merged = merged.join_asof(
        fund,
        left_on="decision_ts_ms",
        right_on="fund_avail_ms",
        strategy="backward",
    )

    # Metrics OI 15m % change with strict LOCF <= oi_max_stale_ms
    met = metrics.sort("available_ts_ms").with_columns(
        ((pl.col("sum_open_interest") - pl.col("sum_open_interest").shift(3)) / pl.col("sum_open_interest").shift(3)).alias("_oi_chg_15m"),
        (pl.col("available_ts_ms") - pl.col("available_ts_ms").shift(3)).alias("_oi_span_ms"),
    ).with_columns(
        pl.when(pl.col("_oi_span_ms") <= oi_max_stale_ms + 900_000)
        .then(pl.col("_oi_chg_15m"))
        .otherwise(None)
        .alias("oi_change_15m_pct")
    ).select(["available_ts_ms", "oi_change_15m_pct"])

    merged = merged.join_asof(
        met,
        left_on="decision_ts_ms",
        right_on="available_ts_ms",
        strategy="backward",
        tolerance=oi_max_stale_ms,
    )

    sig_s = merged["sigma_short"].to_numpy()
    sig_24 = merged["sigma_24h"].to_numpy()
    sig_safe = np.fmax(sig_s, sig_24)
    lev_arr = np.array(
        [compute_leverage_star(float(a), float(b), leverage_k, min_leverage, max_leverage) for a, b in zip(sig_s, sig_24)],
        dtype=np.int32,
    )

    return merged.with_columns(
        pl.Series("sigma_safe", sig_safe),
        pl.Series("leverage_star", lev_arr),
        pl.col("close").alias("ref_close"),
    ).select([
        "decision_ts_ms",
        "ref_close",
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
    ])
```

- [ ] **Step 4: Implement `src/moon_copilot/features/cusum.py`**

Create `src/moon_copilot/features/cusum.py`:
```python
from __future__ import annotations

import math
import numpy as np
import polars as pl

from moon_copilot.config import LOCKED_FEATURES


def sample_cusum_events(
    panel: pl.DataFrame,
    horizon_min: int = 30,
    cusum_c: float = 2.5,
    cooldown_min: int = 30,
) -> pl.DataFrame:
    """Horizon-scaled two-sided CUSUM sampler with strict per-side cooldown and side-aligned features."""
    ts = panel["decision_ts_ms"].to_numpy()
    rets = panel["spot_ret_1m"].to_numpy()
    sig1m = panel["sigma_1m_24h"].to_numpy()
    scale = math.sqrt(horizon_min / 5.0)
    cooldown_ms = cooldown_min * 60_000

    s_pos = 0.0
    s_neg = 0.0
    last_long_ms = -10**18
    last_short_ms = -10**18

    indices: list[int] = []
    sides: list[int] = []

    for i in range(len(ts)):
        r = rets[i]
        sig = sig1m[i]
        if not (np.isfinite(r) and np.isfinite(sig) and sig > 0.0):
            continue
        h = cusum_c * sig * scale
        s_pos = max(0.0, s_pos + r)
        s_neg = min(0.0, s_neg + r)

        if s_pos >= h:
            s_pos = 0.0
            if ts[i] - last_long_ms >= cooldown_ms:
                indices.append(i)
                sides.append(1)
                last_long_ms = int(ts[i])
        if s_neg <= -h:
            s_neg = 0.0
            if ts[i] - last_short_ms >= cooldown_ms:
                indices.append(i)
                sides.append(-1)
                last_short_ms = int(ts[i])

    if not indices:
        return pl.DataFrame(
            schema={
                "decision_ts_ms": pl.Int64,
                "side": pl.Int8,
                "leverage_star": pl.Int32,
                "ref_close": pl.Float64,
                "sigma_short": pl.Float64,
                "sigma_24h": pl.Float64,
                "sigma_safe": pl.Float64,
                **{name: pl.Float64 for name in LOCKED_FEATURES},
            }
        )

    picked = panel[indices].with_columns(pl.Series("side", sides, dtype=pl.Int8))
    return picked.with_columns(
        (pl.col("ema_slope_15m") * pl.col("side")).alias("ema_slope_15m_aligned"),
        (pl.col("signed_vol_imb_5m") * pl.col("side")).alias("signed_vol_imb_5m_aligned"),
        (pl.col("perp_spot_basis_bps") * pl.col("side")).alias("perp_spot_basis_bps_aligned"),
        (pl.col("funding_rate_z30d") * pl.col("side")).alias("funding_rate_z30d_aligned"),
    ).select([
        "decision_ts_ms",
        "side",
        "leverage_star",
        "ref_close",
        "sigma_short",
        "sigma_24h",
        "sigma_safe",
        *LOCKED_FEATURES,
    ])
```

- [ ] **Step 5: Run tests and commit**

Run: `cmd /c "uv run pytest tests/test_features_and_cusum.py -v"`
Expected: PASS (`4 passed`).

Run: `cmd /c 'git add src/moon_copilot/features/__init__.py src/moon_copilot/features/pit_features.py src/moon_copilot/features/cusum.py tests/test_features_and_cusum.py && git commit -m "feat: add point-in-time 8-feature panel and horizon-scaled CUSUM sampler"'`

---

### Task 4: Numba Continuous 1s Barrier Simulator (Variants A/B, Dual Execution Modes, Entry/Exit Drag & India Tax Sensitivity)

**Files:**
- Create: `src/moon_copilot/sim/__init__.py`
- Create: `src/moon_copilot/sim/contract_sim.py`
- Test: `tests/test_contract_sim.py`

**Interfaces:**
- Produces:
  - `OUTCOME_BUST = 0`, `OUTCOME_TIMEOUT = 1`, `OUTCOME_TARGET = 2`
  - `ContractParams` dataclass (`target_g=2.0`, `horizon_sec=1800`, `fee_open=0.01`, `fee_perf=0.10`, `fee_inside=False`, `d_entry=0.0`, `d_exit=0.0`, `manual_close=False`, `p_miss=0.05`, `basis_stress=0.0`)
  - `simulate_events_1s(ts_1s: np.ndarray, high_1s: np.ndarray, low_1s: np.ndarray, close_1s: np.ndarray, decision_ts_ms: np.ndarray, sides: np.ndarray, leverages: np.ndarray, delay_entry_ms: np.ndarray, delay_exit_ms: np.ndarray, miss_flags: np.ndarray, params: ContractParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]` returning `(outcomes, pnls, exit_ts_ms)`
  - `apply_india_tax_regime(pnls: np.ndarray, regime: str) -> np.ndarray` (`"zero"`, `"net_30"`, `"gross_30_no_offset"`).

- [ ] **Step 1: Write failing tests covering all contract branches and collision rules**

Create `tests/test_contract_sim.py`:
```python
import numpy as np
import pytest

from moon_copilot.sim.contract_sim import (
    OUTCOME_BUST,
    OUTCOME_TARGET,
    OUTCOME_TIMEOUT,
    ContractParams,
    apply_india_tax_regime,
    simulate_events_1s,
)


def _flat_1s_path(n_sec: int = 200, base_price: float = 100.0):
    ts = np.arange(n_sec, dtype=np.int64) * 1000
    h = np.full(n_sec, base_price, dtype=np.float64)
    l = np.full(n_sec, base_price, dtype=np.float64)
    c = np.full(n_sec, base_price, dtype=np.float64)
    return ts, h, l, c


def test_bust_first_tie_same_second_candle():
    ts, h, l, c = _flat_1s_path(200, 100.0)
    # Leverage 50x => Bust is -2% (98.0), +200% target is +4% (104.0)
    # At t=10s (after 2s entry delay at t=2s), candle touches BOTH 97.9 and 104.5 -> MUST resolve Bust
    h[10] = 104.5
    l[10] = 97.9

    outcomes, pnls, exit_ts = simulate_events_1s(
        ts, h, l, c,
        decision_ts_ms=np.array([0], dtype=np.int64),
        sides=np.array([1], dtype=np.int8),
        leverages=np.array([50], dtype=np.int32),
        delay_entry_ms=np.array([2000], dtype=np.int64),
        delay_exit_ms=np.array([0], dtype=np.int64),
        miss_flags=np.array([False]),
        params=ContractParams(target_g=2.0, horizon_sec=100, fee_inside=False, fee_perf=0.10),
    )
    assert outcomes[0] == OUTCOME_BUST
    assert pnls[0] == pytest.approx(-1.01)
    assert exit_ts[0] == 10_000


def test_variant_a_vs_variant_b_auto_tp_exact_payout_and_drag_inside_leverage():
    ts, h, l, c = _flat_1s_path(200, 100.0)
    h[20] = 104.1  # hits +200% at 50x

    # Variant A, 5 bps exit drag -> inside 50x = 50 * 0.0005 = 0.025 (2.5% of stake)
    p_a = ContractParams(target_g=2.0, horizon_sec=100, fee_inside=False, fee_perf=0.10, d_exit=0.0005)
    o_a, pnl_a, _ = simulate_events_1s(
        ts, h, l, c,
        np.array([0], dtype=np.int64), np.array([1], dtype=np.int8), np.array([50], dtype=np.int32),
        np.array([2000], dtype=np.int64), np.array([0], dtype=np.int64), np.array([False]),
        p_a,
    )
    assert o_a[0] == OUTCOME_TARGET
    # Gross stake return = 2.0 - 0.025 = 1.975 -> 0.9 * 1.975 - 0.01 = 1.7675
    assert pnl_a[0] == pytest.approx(1.7675)

    # Variant B (fee_inside=True), zero drag -> 0.99 * (0.9 * 2.0) - 0.01 = 1.772
    p_b = ContractParams(target_g=2.0, horizon_sec=100, fee_inside=True, fee_perf=0.10, d_exit=0.0)
    _, pnl_b, _ = simulate_events_1s(
        ts, h, l, c,
        np.array([0], dtype=np.int64), np.array([1], dtype=np.int8), np.array([50], dtype=np.int32),
        np.array([2000], dtype=np.int64), np.array([0], dtype=np.int64), np.array([False]),
        p_b,
    )
    assert pnl_b[0] == pytest.approx(1.772)


def test_manual_close_bust_during_exit_delay_becomes_bust():
    ts, h, l, c = _flat_1s_path(200, 100.0)
    # Hits +200% trigger at t=20s, but crashes to Bust at t=23s before 5s manual exit finishes at t=25s
    h[20] = 104.2
    l[23] = 97.5
    c[25] = 103.5

    params = ContractParams(target_g=2.0, horizon_sec=100, manual_close=True, fee_inside=False, fee_perf=0.10)
    outcomes, pnls, exit_ts = simulate_events_1s(
        ts, h, l, c,
        np.array([0], dtype=np.int64), np.array([1], dtype=np.int8), np.array([50], dtype=np.int32),
        np.array([2000], dtype=np.int64), np.array([5000], dtype=np.int64), np.array([False]),
        params,
    )
    assert outcomes[0] == OUTCOME_BUST
    assert pnls[0] == pytest.approx(-1.01)
    assert exit_ts[0] == 23_000


def test_time_truncated_exit_and_india_tax_regimes():
    ts, h, l, c = _flat_1s_path(200, 100.0)
    c[102] = 101.0  # +1% at 50x => +50% gross
    params = ContractParams(target_g=2.0, horizon_sec=100, fee_inside=False, fee_perf=0.10)
    outcomes, pnls, _ = simulate_events_1s(
        ts, h, l, c,
        np.array([0], dtype=np.int64), np.array([1], dtype=np.int8), np.array([50], dtype=np.int32),
        np.array([2000], dtype=np.int64), np.array([0], dtype=np.int64), np.array([False]),
        params,
    )
    assert outcomes[0] == OUTCOME_TIMEOUT
    assert pnls[0] == pytest.approx(0.9 * 0.5 - 0.01)

    mixed = np.array([1.79, -1.01])
    assert apply_india_tax_regime(mixed, "gross_30_no_offset") == pytest.approx(np.array([1.79 * 0.70, -1.01]))
```

- [ ] **Step 2: Run failing tests**

Run: `cmd /c "uv run pytest tests/test_contract_sim.py -v"`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/moon_copilot/sim/__init__.py` and `src/moon_copilot/sim/contract_sim.py`**

Create `src/moon_copilot/sim/__init__.py`:
```python
"""Contract-faithful Numba 1s barrier simulator."""
```

Create `src/moon_copilot/sim/contract_sim.py`:
```python
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numba import njit

OUTCOME_BUST = 0
OUTCOME_TIMEOUT = 1
OUTCOME_TARGET = 2


@dataclass(frozen=True)
class ContractParams:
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


@njit
def _net_pnl(r_gross: float, fee_open: float, fee_perf: float, fee_inside: bool) -> float:
    scale = (1.0 - fee_open) if fee_inside else 1.0
    if r_gross > 0.0:
        return scale * (1.0 - fee_perf) * r_gross - fee_open
    clipped = r_gross if r_gross > -1.0 else -1.0
    return scale * clipped - fee_open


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
        if side == 1:
            p_entry = ref_entry * (1.0 + d_entry + basis_stress)
            bust_px = p_entry * (1.0 - 1.0 / lev)
            tp_px = p_entry * (1.0 + target_g / lev)
        else:
            p_entry = ref_entry * (1.0 - d_entry - basis_stress)
            bust_px = p_entry * (1.0 + 1.0 / lev)
            tp_px = p_entry * (1.0 - target_g / lev)

        end_ms = ts_1s[i0] + horizon_ms
        i_end = np.searchsorted(ts_1s, end_ms)
        if i_end >= n_bars:
            i_end = n_bars - 1

        tp_triggered_ms = -1
        target_exit_ms = -1
        resolved = False

        for j in range(i0 + 1, i_end + 1):
            hi = high_1s[j]
            lo = low_1s[j]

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
                    p_exit = close_1s[j]
                    r_price = ((p_exit / p_entry) - 1.0) * side
                    r_gross = lev * (r_price - d_exit)
                    outcomes[idx] = OUTCOME_TARGET
                    pnls[idx] = _net_pnl(r_gross, fee_open, fee_perf, fee_inside)
                    exit_ts[idx] = ts_1s[j]
                    resolved = True
                    break

        if not resolved:
            p_exit = close_1s[i_end]
            r_price = ((p_exit / p_entry) - 1.0) * side
            r_gross = lev * (r_price - d_exit)
            outcomes[idx] = OUTCOME_TIMEOUT
            pnls[idx] = _net_pnl(r_gross, fee_open, fee_perf, fee_inside)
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
    return _simulate_kernel(
        ts_1s.astype(np.int64, copy=False),
        high_1s.astype(np.float64, copy=False),
        low_1s.astype(np.float64, copy=False),
        close_1s.astype(np.float64, copy=False),
        decision_ts_ms.astype(np.int64, copy=False),
        sides.astype(np.int8, copy=False),
        leverages.astype(np.int32, copy=False),
        delay_entry_ms.astype(np.int64, copy=False),
        delay_exit_ms.astype(np.int64, copy=False),
        miss_flags.astype(np.bool_, copy=False),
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
    if regime == "zero":
        return pnls.copy()
    if regime == "net_30":
        # Taxes aggregate positive net PnL; per-trade scaling reflects net-portfolio reduction when EV > 0
        total = float(np.nansum(pnls))
        return pnls * 0.70 if total > 0.0 else pnls.copy()
    if regime == "gross_30_no_offset":
        return np.where(pnls > 0.0, pnls * 0.70, pnls)
    raise ValueError(f"Unknown tax regime: {regime}")
```

- [ ] **Step 4: Run tests and commit**

Run: `cmd /c "uv run pytest tests/test_contract_sim.py -v"`
Expected: PASS (`4 passed`).

Run: `cmd /c 'git add src/moon_copilot/sim/__init__.py src/moon_copilot/sim/contract_sim.py tests/test_contract_sim.py && git commit -m "feat: add Numba 1s continuous-barrier contract simulator with Variants A/B and manual close"'`

---

### Task 5: CPCV, Uniqueness Weights, 3-Class LightGBM, Calibration, Stationary Block Bootstrap & DSR/PBO

**Files:**
- Create: `src/moon_copilot/eval/__init__.py`
- Create: `src/moon_copilot/eval/cpcv.py`
- Create: `src/moon_copilot/eval/metrics.py`
- Create: `src/moon_copilot/eval/model_runner.py`
- Create: `src/moon_copilot/eval/trial_ledger.py`
- Test: `tests/test_eval_and_metrics.py`

**Interfaces:**
- Produces:
  - `compute_uniqueness_and_neff(entry_ts_ms: np.ndarray, exit_ts_ms: np.ndarray) -> tuple[np.ndarray, float]`
  - `generate_cpcv_splits(entry_ts_ms: np.ndarray, exit_ts_ms: np.ndarray, n_groups: int = 6, k_test: int = 2, embargo_ms: int = 1_800_000) -> list[tuple[np.ndarray, np.ndarray]]`
  - `stationary_block_bootstrap_p05(pnls: np.ndarray, expected_block_len: float = 10.0, n_boot: int = 2000, seed: int = 42) -> float`
  - `deflated_sharpe_ratio(sharpes_per_trial: np.ndarray, selected_idx: int, n_obs: int) -> float` and `compute_pbo_from_matrix(fold_trial_sharpes: np.ndarray) -> float`
  - `run_cpcv_lightgbm(X: np.ndarray, outcomes: np.ndarray, pnls: np.ndarray, entry_ts_ms: np.ndarray, exit_ts_ms: np.ndarray) -> dict`
  - `append_trial_record(ledger_path: Path, record: dict) -> int` (returns updated `n_trials`).

- [ ] **Step 1: Write failing tests for overlap purging, sparse-fold safety, uniqueness $N_{\text{eff}}$, DSR/PBO, and bootstrap**

Create `tests/test_eval_and_metrics.py`:
```python
from pathlib import Path
import numpy as np
import pytest

from moon_copilot.eval.cpcv import compute_uniqueness_and_neff, generate_cpcv_splits
from moon_copilot.eval.metrics import (
    brier_skill_score,
    compute_pbo_from_matrix,
    deflated_sharpe_ratio,
    stationary_block_bootstrap_p05,
)
from moon_copilot.eval.model_runner import run_cpcv_lightgbm
from moon_copilot.eval.trial_ledger import append_trial_record


def test_cpcv_purges_every_overlapping_train_interval_and_applies_embargo():
    n = 120
    entry = np.arange(n, dtype=np.int64) * 600_000  # every 10m
    exit_ = entry + 1_800_000  # 30m duration -> overlaps neighbors
    splits = generate_cpcv_splits(entry, exit_, n_groups=6, k_test=2, embargo_ms=600_000)
    assert len(splits) == 15  # C(6, 2)

    for train_idx, test_idx in splits:
        assert len(np.intersect1d(train_idx, test_idx)) == 0
        for tr in train_idx:
            for te in test_idx:
                # No overlap between train [entry, exit] and test [entry, exit + embargo]
                no_overlap = (exit_[tr] < entry[te]) or (entry[tr] > exit_[te] + 600_000)
                assert no_overlap


def test_uniqueness_weights_and_neff_penalize_overlapping_labels():
    # 10 completely identical overlapping trades -> N_eff << 10
    entry = np.zeros(10, dtype=np.int64)
    exit_ = np.full(10, 1_800_000, dtype=np.int64)
    w, n_eff = compute_uniqueness_and_neff(entry, exit_)
    assert np.allclose(w, 0.1)
    assert n_eff == pytest.approx(1.0)


def test_metrics_dsr_pbo_bss_and_stationary_bootstrap():
    rng = np.random.default_rng(7)
    pnls = rng.normal(0.05, 0.5, size=300)
    p05 = stationary_block_bootstrap_p05(pnls, expected_block_len=10.0, n_boot=500, seed=7)
    assert np.isfinite(p05)
    assert p05 < float(np.mean(pnls))

    dsr = deflated_sharpe_ratio(np.array([0.05, 0.12, 0.35]), selected_idx=2, n_obs=500)
    assert 0.0 <= dsr <= 1.0

    # 8 folds x 4 trials matrix where trial 0 always wins IS & OOS -> PBO = 0.0
    mat = np.array([[2.0, 0.1, -0.5, 0.2]] * 8)
    assert compute_pbo_from_matrix(mat) <= 0.5

    y_true = np.array([0, 1, 2, 0, 1, 2])
    probs_base = np.full((6, 3), 1 / 3)
    assert brier_skill_score(y_true, probs_base, probs_base) == pytest.approx(0.0)


def test_cpcv_lightgbm_handles_sparse_folds_and_returns_realized_ev_metrics():
    rng = np.random.default_rng(12)
    n = 180
    X = rng.normal(size=(n, 8))
    # Slight separable signal for target class
    score = X[:, 0] + 0.5 * X[:, 1]
    outcomes = np.where(score > 0.7, 2, np.where(score < -0.5, 0, 1)).astype(np.int8)
    pnls = np.where(outcomes == 2, 1.79, np.where(outcomes == 0, -1.01, -0.05))
    entry = np.arange(n, dtype=np.int64) * 1_800_000
    exit_ = entry + 1_800_000

    res = run_cpcv_lightgbm(X, outcomes, pnls, entry, exit_)
    assert "realized_ev_mean" in res
    assert "bootstrap_p05_ev" in res
    assert "brier_skill_score" in res
    assert "target_recall" in res
    assert "n_eff" in res


def test_trial_ledger_appends_monotonically(tmp_path: Path):
    lp = tmp_path / "trial_ledger.jsonl"
    assert append_trial_record(lp, {"trial_name": "gate1a_btc_30m", "sharpe": 0.1}) == 1
    assert append_trial_record(lp, {"trial_name": "gate1a_stress", "sharpe": 0.05}) == 2
```

- [ ] **Step 2: Run failing tests**

Run: `cmd /c "uv run pytest tests/test_eval_and_metrics.py -v"`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/moon_copilot/eval/{__init__,cpcv,metrics,model_runner,trial_ledger}.py`**

Create `src/moon_copilot/eval/__init__.py`:
```python
"""CPCV, uniqueness weighting, calibration, bootstrap, DSR/PBO, and trial logging."""
```

Create `src/moon_copilot/eval/cpcv.py`:
```python
from __future__ import annotations

from itertools import combinations
import numpy as np


def compute_uniqueness_and_neff(
    entry_ts_ms: np.ndarray, exit_ts_ms: np.ndarray
) -> tuple[np.ndarray, float]:
    """Compute López de Prado average sample uniqueness and effective sample size N_eff."""
    n = len(entry_ts_ms)
    if n == 0:
        return np.empty(0, dtype=np.float64), 0.0

    # Sweep-line exact interval concurrency integration
    events: list[tuple[int, int]] = []
    for i in range(n):
        s = int(entry_ts_ms[i])
        e = max(s + 1, int(exit_ts_ms[i]))
        events.append((s, 1))
        events.append((e, -1))
    events.sort(key=lambda x: (x[0], x[1]))

    uniq_pts: list[int] = []
    conc_vals: list[int] = []
    cur = 0
    idx = 0
    m = len(events)
    while idx < m:
        t = events[idx][0]
        while idx < m and events[idx][0] == t:
            cur += events[idx][1]
            idx += 1
        uniq_pts.append(t)
        conc_vals.append(cur)

    pts = np.asarray(uniq_pts, dtype=np.int64)
    cvals = np.asarray(conc_vals[:-1], dtype=np.float64)
    dt = np.diff(pts).astype(np.float64)
    inv_c = np.where(cvals > 0.0, 1.0 / cvals, 0.0)
    cum_weighted = np.concatenate([[0.0], np.cumsum(dt * inv_c)])

    weights = np.empty(n, dtype=np.float64)
    for i in range(n):
        s = int(entry_ts_ms[i])
        e = max(s + 1, int(exit_ts_ms[i]))
        i_s = int(np.searchsorted(pts, s))
        i_e = int(np.searchsorted(pts, e))
        weights[i] = (cum_weighted[i_e] - cum_weighted[i_s]) / float(e - s)

    n_eff = float(np.sum(weights))
    return weights, n_eff


def generate_cpcv_splits(
    entry_ts_ms: np.ndarray,
    exit_ts_ms: np.ndarray,
    n_groups: int = 6,
    k_test: int = 2,
    embargo_ms: int = 1_800_000,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate Combinatorial Purged CV splits with full overlap purging and test-end embargo."""
    n = len(entry_ts_ms)
    order = np.argsort(entry_ts_ms)
    groups = np.array_split(order, n_groups)
    splits: list[tuple[np.ndarray, np.ndarray]] = []

    for test_g_ids in combinations(range(n_groups), k_test):
        test_idx = np.sort(np.concatenate([groups[g] for g in test_g_ids]))
        is_test = np.zeros(n, dtype=bool)
        is_test[test_idx] = True

        # Build contiguous test block spans [min_entry, max_exit + embargo]
        test_blocks: list[tuple[int, int]] = []
        for g in test_g_ids:
            g_idx = groups[g]
            if len(g_idx) > 0:
                test_blocks.append(
                    (int(np.min(entry_ts_ms[g_idx])), int(np.max(exit_ts_ms[g_idx])) + embargo_ms)
                )

        keep_train: list[int] = []
        for i in range(n):
            if is_test[i]:
                continue
            s_i = int(entry_ts_ms[i])
            e_i = int(exit_ts_ms[i])
            overlaps = False
            for b_start, b_end in test_blocks:
                if not (e_i < b_start or s_i > b_end):
                    overlaps = True
                    break
            if not overlaps:
                keep_train.append(i)
        splits.append((np.asarray(keep_train, dtype=np.int64), test_idx))

    return splits
```

Create `src/moon_copilot/eval/metrics.py`:
```python
from __future__ import annotations

import math
from itertools import combinations
import numpy as np
from scipy.stats import norm


def stationary_block_bootstrap_p05(
    pnls: np.ndarray,
    expected_block_len: float = 10.0,
    n_boot: int = 2000,
    seed: int = 42,
) -> float:
    """Politis-Romano stationary block bootstrap 5th-percentile lower bound on mean PnL."""
    clean = pnls[np.isfinite(pnls)]
    n = len(clean)
    if n == 0:
        return float("nan")
    p_stop = 1.0 / max(1.0, expected_block_len)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        sample = np.empty(n, dtype=np.float64)
        pos = int(rng.integers(0, n))
        for k in range(n):
            sample[k] = clean[pos]
            if rng.random() < p_stop:
                pos = int(rng.integers(0, n))
            else:
                pos = (pos + 1) % n
        means[b] = float(np.mean(sample))
    return float(np.percentile(means, 5.0))


def per_event_sharpe(pnls: np.ndarray) -> float:
    clean = pnls[np.isfinite(pnls)]
    if len(clean) < 2:
        return 0.0
    std = float(np.std(clean, ddof=1))
    if std <= 1e-12:
        return 0.0
    return float(np.mean(clean) / std)


def deflated_sharpe_ratio(
    sharpes_per_trial: np.ndarray, selected_idx: int, n_obs: int
) -> float:
    """Bailey-Lopez de Prado Deflated Sharpe Ratio on non-annualized per-event Sharpe."""
    if n_obs < 3 or len(sharpes_per_trial) == 0:
        return 0.0
    sr_obs = float(sharpes_per_trial[selected_idx])
    n_trials = max(1, len(sharpes_per_trial))
    if n_trials == 1:
        sr_bench = 0.0
    else:
        sr_std = float(np.std(sharpes_per_trial, ddof=1))
        euler_gamma = 0.5772156649
        z1 = norm.ppf(1.0 - 1.0 / n_trials)
        z2 = norm.ppf(1.0 - 1.0 / (n_trials * math.e))
        sr_bench = sr_std * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)

    se = math.sqrt((1.0 + 0.5 * sr_obs * sr_obs) / max(1, n_obs - 1))
    if se <= 1e-12:
        return 0.0
    return float(norm.cdf((sr_obs - sr_bench) / se))


def compute_pbo_from_matrix(fold_trial_sharpes: np.ndarray) -> float:
    """Probability of Backtest Overfitting (CSCV) across S partitions x N trials."""
    s_rows, n_cols = fold_trial_sharpes.shape
    if s_rows < 2 or n_cols < 2:
        return 1.0
    half = s_rows // 2
    logits: list[float] = []
    all_rows = set(range(s_rows))

    for is_rows in combinations(range(s_rows), half):
        oos_rows = sorted(all_rows - set(is_rows))
        is_perf = np.mean(fold_trial_sharpes[list(is_rows), :], axis=0)
        oos_perf = np.mean(fold_trial_sharpes[oos_rows, :], axis=0)
        best_col = int(np.argmax(is_perf))
        # Relative rank in OOS (1..N)
        ranks = np.argsort(np.argsort(oos_perf)) + 1
        rel_rank = ranks[best_col] / (n_cols + 1.0)
        rel_rank = float(np.clip(rel_rank, 1e-6, 1.0 - 1e-6))
        logits.append(math.log(rel_rank / (1.0 - rel_rank)))

    return float(np.mean(np.array(logits) <= 0.0))


def brier_skill_score(
    y_true: np.ndarray, probs: np.ndarray, base_probs: np.ndarray
) -> float:
    """Multiclass Brier Skill Score vs. fold-internal unconditional class frequencies."""
    n = len(y_true)
    if n == 0:
        return 0.0
    onehot = np.zeros_like(probs, dtype=np.float64)
    onehot[np.arange(n), y_true.astype(np.int64)] = 1.0
    brier_model = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    brier_base = float(np.mean(np.sum((base_probs - onehot) ** 2, axis=1)))
    if brier_base <= 1e-12:
        return 0.0
    return 1.0 - (brier_model / brier_base)
```

Create `src/moon_copilot/eval/model_runner.py`:
```python
from __future__ import annotations

import numpy as np
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression

from moon_copilot.eval.cpcv import compute_uniqueness_and_neff, generate_cpcv_splits
from moon_copilot.eval.metrics import (
    brier_skill_score,
    per_event_sharpe,
    stationary_block_bootstrap_p05,
)
from moon_copilot.sim.contract_sim import OUTCOME_BUST, OUTCOME_TARGET, OUTCOME_TIMEOUT


def _fit_fold_platt_calibrator(raw_probs: np.ndarray, y_train: np.ndarray) -> LogisticRegression | None:
    if len(np.unique(y_train)) < 3 or len(y_train) < 30:
        return None
    eps = 1e-6
    logits = np.log(np.clip(raw_probs, eps, 1.0 - eps))
    lr = LogisticRegression(C=1.0, max_iter=300)
    lr.fit(logits, y_train)
    return lr


def _apply_calibrator(cal: LogisticRegression | None, raw_probs: np.ndarray) -> np.ndarray:
    if cal is None:
        return raw_probs
    eps = 1e-6
    logits = np.log(np.clip(raw_probs, eps, 1.0 - eps))
    calibrated = cal.predict_proba(logits)
    if calibrated.shape[1] == 3:
        return calibrated
    return raw_probs


def run_cpcv_lightgbm(
    X: np.ndarray,
    outcomes: np.ndarray,
    pnls: np.ndarray,
    entry_ts_ms: np.ndarray,
    exit_ts_ms: np.ndarray,
    n_groups: int = 6,
    k_test: int = 2,
    embargo_ms: int = 1_800_000,
    seed: int = 42,
) -> dict:
    """Run purged/embargoed CPCV with 3-class LightGBM, fold-internal EV gating, and realized-PnL metrics."""
    valid_mask = (outcomes >= 0) & np.isfinite(pnls)
    order = np.argsort(entry_ts_ms[valid_mask])
    X_v = X[valid_mask][order]
    y_v = outcomes[valid_mask][order]
    pnl_v = pnls[valid_mask][order]
    ent_v = entry_ts_ms[valid_mask][order]
    ext_v = exit_ts_ms[valid_mask][order]

    weights, n_eff = compute_uniqueness_and_neff(ent_v, ext_v)
    splits = generate_cpcv_splits(ent_v, ext_v, n_groups=n_groups, k_test=k_test, embargo_ms=embargo_ms)

    oos_probs_list: list[np.ndarray] = []
    oos_base_list: list[np.ndarray] = []
    oos_y_list: list[np.ndarray] = []
    oos_taken_pnls: list[np.ndarray] = []
    fold_sharpes: list[float] = []

    for f_idx, (tr_idx, te_idx) in enumerate(splits):
        if len(tr_idx) < 40 or len(te_idx) < 5 or len(np.unique(y_v[tr_idx])) < 3:
            continue

        # Split training fold chronologically 75% core-fit / 25% inner-OOF calibration
        cut = int(len(tr_idx) * 0.75)
        core_idx = tr_idx[:cut]
        cal_idx = tr_idx[cut:]
        if len(np.unique(y_v[core_idx])) < 3 or len(cal_idx) < 15:
            core_idx = tr_idx
            cal_idx = tr_idx

        clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=120,
            learning_rate=0.04,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed + f_idx,
            verbose=-1,
        )
        clf.fit(X_v[core_idx], y_v[core_idx], sample_weight=weights[core_idx])

        cal_raw = clf.predict_proba(X_v[cal_idx])
        cal = _fit_fold_platt_calibrator(cal_raw, y_v[cal_idx])

        te_probs = _apply_calibrator(cal, clf.predict_proba(X_v[te_idx]))

        # Fold-internal expectations (no test leakage!)
        y_tr = y_v[tr_idx]
        p_tr = pnl_v[tr_idx]
        e_target = float(np.mean(p_tr[y_tr == OUTCOME_TARGET])) if np.any(y_tr == OUTCOME_TARGET) else 0.0
        e_timeout = float(np.mean(p_tr[y_tr == OUTCOME_TIMEOUT])) if np.any(y_tr == OUTCOME_TIMEOUT) else 0.0
        e_bust = float(np.mean(p_tr[y_tr == OUTCOME_BUST])) if np.any(y_tr == OUTCOME_BUST) else -1.01

        ev_hat = (
            te_probs[:, OUTCOME_BUST] * e_bust
            + te_probs[:, OUTCOME_TIMEOUT] * e_timeout
            + te_probs[:, OUTCOME_TARGET] * e_target
        )
        taken_mask = ev_hat > 0.0
        taken_pnls = pnl_v[te_idx][taken_mask]

        base_freq = np.bincount(y_tr.astype(np.int64), minlength=3) / float(len(y_tr))
        oos_probs_list.append(te_probs)
        oos_base_list.append(np.tile(base_freq, (len(te_idx), 1)))
        oos_y_list.append(y_v[te_idx])
        oos_taken_pnls.append(taken_pnls)
        fold_sharpes.append(per_event_sharpe(taken_pnls) if len(taken_pnls) >= 5 else 0.0)

    if not oos_y_list:
        return {
            "n_events": int(len(y_v)),
            "n_eff": float(n_eff),
            "n_taken": 0,
            "realized_ev_mean": float("nan"),
            "bootstrap_p05_ev": float("nan"),
            "brier_skill_score": float("nan"),
            "target_recall": 0.0,
            "fold_sharpes": np.array([0.0]),
            "oos_sharpe": 0.0,
        }

    all_probs = np.vstack(oos_probs_list)
    all_base = np.vstack(oos_base_list)
    all_y = np.concatenate(oos_y_list)
    all_taken = np.concatenate(oos_taken_pnls) if oos_taken_pnls else np.empty(0, dtype=np.float64)

    pred_cls = np.argmax(all_probs, axis=1)
    target_mask = all_y == OUTCOME_TARGET
    target_recall = float(np.mean(pred_cls[target_mask] == OUTCOME_TARGET)) if np.any(target_mask) else 0.0

    return {
        "n_events": int(len(y_v)),
        "n_eff": float(n_eff),
        "n_taken": int(len(all_taken)),
        "realized_ev_mean": float(np.mean(all_taken)) if len(all_taken) > 0 else float("nan"),
        "bootstrap_p05_ev": stationary_block_bootstrap_p05(all_taken) if len(all_taken) > 5 else float("nan"),
        "brier_skill_score": brier_skill_score(all_y, all_probs, all_base),
        "target_recall": target_recall,
        "fold_sharpes": np.asarray(fold_sharpes, dtype=np.float64),
        "oos_sharpe": per_event_sharpe(all_taken),
    }
```

Create `src/moon_copilot/eval/trial_ledger.py`:
```python
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def append_trial_record(ledger_path: Path, record: dict) -> int:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    existing = 0
    if ledger_path.exists():
        existing = sum(1 for _ in ledger_path.open("r", encoding="utf-8"))
    payload = {
        "trial_id": existing + 1,
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        **record,
    }
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, default=str) + "\n")
    return existing + 1
```

- [ ] **Step 4: Run tests and commit**

Run: `cmd /c "uv run pytest tests/test_eval_and_metrics.py -v"`
Expected: PASS (`5 passed`).

Run: `cmd /c 'git add src/moon_copilot/eval/__init__.py src/moon_copilot/eval/cpcv.py src/moon_copilot/eval/metrics.py src/moon_copilot/eval/model_runner.py src/moon_copilot/eval/trial_ledger.py tests/test_eval_and_metrics.py && git commit -m "feat: add CPCV purging, uniqueness weights, 3-class LightGBM, bootstrap EV, and DSR/PBO ledger"'`

---

### Task 6: Gate 1a End-to-End Orchestrator, Multi-Scenario Stress Runner & Synthetic E2E Test

**Files:**
- Create: `src/moon_copilot/run_gate1a.py`
- Test: `tests/test_gate1a_e2e.py`

**Interfaces:**
- Produces:
  - `evaluate_gate1a(cfg: Gate1aConfig, skip_download: bool = False) -> dict`
  - CLI entrypoint `python -m moon_copilot.run_gate1a` running Gate 1a (`BTCUSDT`, `30m`, `+200%`, `k = 3.0`), executing stress scenarios (`Auto-TP` vs `Manual-Close`, `Variant A` vs `Variant B`, `f_perf ∈ {0.10, 0.15, 0.20}`, `p50=2.5s / p95=6.0s / stress=10.0s` lognormal latency, basis stress from empirical Spot-vs-Futures 1m divergence, India tax `0% / 30% net / 30% gross`), writing `reports/gate1a_summary.md` and Trial #1 to `reports/trial_ledger.jsonl`.

- [ ] **Step 1: Write failing end-to-end synthetic smoke test**

Create `tests/test_gate1a_e2e.py`:
```python
from pathlib import Path
import numpy as np
import polars as pl

from moon_copilot.config import Gate1aConfig
from moon_copilot.run_gate1a import evaluate_gate1a


def test_gate1a_end_to_end_pipeline_on_synthetic_parquet(tmp_path: Path):
    cfg = Gate1aConfig.default_12m_window(
        end_month="2026-11",
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
    )
    sym = cfg.symbol
    rng = np.random.default_rng(101)

    # Create 5 days of synthetic 1m + 1s inside first train month (2025-12)
    m = cfg.train_months[0]
    n_min = 5 * 1440
    start_ms = cfg.train_start_ms
    ts_1m = start_ms + np.arange(n_min, dtype=np.int64) * 60_000
    rets_1m = rng.normal(0.0, 0.001, size=n_min)
    px_1m = 90_000.0 * np.exp(np.cumsum(rets_1m))
    vol_1m = rng.uniform(20.0, 200.0, size=n_min)

    spot_1m = pl.DataFrame({
        "ts_ms": ts_1m, "close_ts_ms": ts_1m + 59_999,
        "open": px_1m, "high": px_1m * 1.001, "low": px_1m * 0.999, "close": px_1m,
        "volume": vol_1m, "taker_buy_base_vol": vol_1m * 0.5,
    })
    fut_1m = spot_1m.with_columns((pl.col("close") * 1.0002).alias("close"))

    n_sec = n_min * 60
    ts_1s = start_ms + np.arange(n_sec, dtype=np.int64) * 1000
    px_1s = np.repeat(px_1m, 60) * np.exp(rng.normal(0.0, 0.0002, size=n_sec))
    spot_1s = pl.DataFrame({
        "ts_ms": ts_1s,
        "open": px_1s,
        "high": px_1s * 1.0003,
        "low": px_1s * 0.9997,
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

    summary = evaluate_gate1a(cfg, skip_download=True, log_trials=True)
    assert "verdict" in summary
    assert summary["n_events"] > 0
    assert "pbo_across_scenarios" in summary
    assert (cfg.reports_dir / "gate1a_summary.md").exists()
    assert (cfg.reports_dir / "trial_ledger.jsonl").exists()
```

- [ ] **Step 2: Run failing test**

Run: `cmd /c "uv run pytest tests/test_gate1a_e2e.py -v"`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/moon_copilot/run_gate1a.py`**

Create `src/moon_copilot/run_gate1a.py`:
```python
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import polars as pl

from moon_copilot.config import Gate1aConfig, LOCKED_FEATURES
from moon_copilot.data.downloader import download_gate1a_data
from moon_copilot.eval.metrics import compute_pbo_from_matrix, deflated_sharpe_ratio
from moon_copilot.eval.model_runner import run_cpcv_lightgbm
from moon_copilot.eval.trial_ledger import append_trial_record
from moon_copilot.features.cusum import sample_cusum_events
from moon_copilot.features.pit_features import build_1m_feature_panel
from moon_copilot.sim.contract_sim import (
    ContractParams,
    apply_india_tax_regime,
    simulate_events_1s,
)


def _load_concat_parquet(cfg: Gate1aConfig, subdir: str) -> pl.DataFrame:
    files = sorted((cfg.data_dir / subdir / cfg.symbol).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {cfg.data_dir / subdir / cfg.symbol}")
    df = pl.concat([pl.read_parquet(f) for f in files]).sort("ts_ms")
    if df.height > 0:
        cfg.validate_holdout_lock(int(df["ts_ms"].max()))
    return df


def _sample_lognormal_delays_ms(n: int, median_s: float, p95_s: float, seed: int) -> np.ndarray:
    if median_s <= 0.0:
        return np.zeros(n, dtype=np.int64)
    mu = math.log(median_s)
    sigma = (math.log(p95_s) - mu) / 1.6448536
    rng = np.random.default_rng(seed)
    return (rng.lognormal(mean=mu, sigma=max(0.01, sigma), size=n) * 1000.0).astype(np.int64)


def evaluate_gate1a(
    cfg: Gate1aConfig,
    skip_download: bool = False,
    log_trials: bool = True,
) -> dict:
    if not skip_download:
        download_gate1a_data(cfg)

    spot_1m = _load_concat_parquet(cfg, "spot_1m")
    fut_1m = _load_concat_parquet(cfg, "futures_1m")
    spot_1s = _load_concat_parquet(cfg, "spot_1s")
    funding = _load_concat_parquet(cfg, "funding")
    metrics = _load_concat_parquet(cfg, "metrics")

    # Empirical 1m Spot-vs-Futures high/low divergence p95 as conservative basis stress prior
    basis_join = spot_1m.join(fut_1m, on="ts_ms", suffix="_f")
    basis_rel = ((basis_join["close_f"] - basis_join["close"]).abs() / basis_join["close"]).to_numpy()
    basis_stress_p95 = float(np.nanpercentile(basis_rel, 95)) if len(basis_rel) else 0.0005

    panel = build_1m_feature_panel(
        spot_1m, fut_1m, funding, metrics,
        horizon_min=cfg.horizon_min,
        leverage_k=cfg.leverage_k,
        min_leverage=cfg.min_leverage,
        max_leverage=cfg.max_leverage,
        feed_latency_ms=cfg.feed_latency_ms,
        oi_max_stale_ms=cfg.oi_max_stale_ms,
    )
    events = sample_cusum_events(panel, horizon_min=cfg.horizon_min, cusum_c=cfg.cusum_c, cooldown_min=cfg.horizon_min)
    events = events.filter(pl.col("leverage_star") > 0)

    ts_1s = spot_1s["ts_ms"].to_numpy()
    hi_1s = spot_1s["high"].to_numpy()
    lo_1s = spot_1s["low"].to_numpy()
    cl_1s = spot_1s["close"].to_numpy()

    dec_ts = events["decision_ts_ms"].to_numpy()
    sides = events["side"].to_numpy()
    levs = events["leverage_star"].to_numpy()
    X = events.select(list(LOCKED_FEATURES)).to_numpy()

    n_ev = len(dec_ts)
    mean_spacing_min = (
        float(np.mean(np.diff(np.sort(dec_ts))) / 60_000.0) if n_ev > 1 else float("nan")
    )

    # Pre-registered Gate 1a stress matrix (primary = manual_close + p95_6s + Variant A/B worst case)
    scenarios = [
        ("auto_tp_varA_f10_p95", ContractParams(target_g=2.0, horizon_sec=1800, fee_perf=0.10, fee_inside=False, manual_close=False, basis_stress=basis_stress_p95), "p95_6s"),
        ("manual_varA_f10_p95", ContractParams(target_g=2.0, horizon_sec=1800, fee_perf=0.10, fee_inside=False, manual_close=True, d_entry=0.0002, d_exit=0.0002, basis_stress=basis_stress_p95), "p95_6s"),
        ("manual_varB_f15_p95", ContractParams(target_g=2.0, horizon_sec=1800, fee_perf=0.15, fee_inside=True, manual_close=True, d_entry=0.0002, d_exit=0.0002, basis_stress=basis_stress_p95), "p95_6s"),
        ("manual_varA_f20_10s", ContractParams(target_g=2.0, horizon_sec=1800, fee_perf=0.20, fee_inside=False, manual_close=True, d_entry=0.0003, d_exit=0.0003, basis_stress=basis_stress_p95), "stress_10s"),
    ]

    results: dict[str, dict] = {}
    sharpes: list[float] = []
    fold_sharpe_cols: list[np.ndarray] = []
    rng_miss = np.random.default_rng(77)

    for sc_name, params, lag_mode in scenarios:
        if lag_mode == "p95_6s":
            d_ent = _sample_lognormal_delays_ms(n_ev, 2.5, 6.0, seed=11)
            d_ext = _sample_lognormal_delays_ms(n_ev, 2.5, 6.0, seed=22)
        else:
            d_ent = np.full(n_ev, 10_000, dtype=np.int64)
            d_ext = np.full(n_ev, 10_000, dtype=np.int64)
        miss = rng_miss.random(n_ev) < params.p_miss

        outcomes, pnls, exit_ts = simulate_events_1s(
            ts_1s, hi_1s, lo_1s, cl_1s, dec_ts, sides, levs, d_ent, d_ext, miss, params
        )
        metrics = run_cpcv_lightgbm(X, outcomes, pnls, dec_ts + d_ent, exit_ts)
        tax_ev = {
            reg: float(np.nanmean(apply_india_tax_regime(pnls, reg))) if n_ev > 0 else float("nan")
            for reg in ("zero", "net_30", "gross_30_no_offset")
        }
        metrics["unfiltered_tax_ev"] = tax_ev
        results[sc_name] = metrics
        sharpes.append(float(metrics["oos_sharpe"]))
        fold_sharpe_cols.append(metrics["fold_sharpes"])

    # Pre-registered Trial #2: compression-conditioned subset (atr_pct_rank_24h < 0.40) on manual f_perf=0.10
    comp_mask = events["atr_pct_rank_24h"].fill_null(1.0).to_numpy() < 0.40
    d_ent_p95 = _sample_lognormal_delays_ms(n_ev, 2.5, 6.0, seed=11)
    d_ext_p95 = _sample_lognormal_delays_ms(n_ev, 2.5, 6.0, seed=22)
    miss_c = np.random.default_rng(78).random(n_ev) < 0.05
    if int(np.sum(comp_mask)) >= 60:
        c_out, c_pnl, c_exit = simulate_events_1s(
            ts_1s, hi_1s, lo_1s, cl_1s,
            dec_ts[comp_mask], sides[comp_mask], levs[comp_mask],
            d_ent_p95[comp_mask], d_ext_p95[comp_mask], miss_c[comp_mask],
            scenarios[1][1],
        )
        comp_metrics = run_cpcv_lightgbm(X[comp_mask], c_out, c_pnl, dec_ts[comp_mask] + d_ent_p95[comp_mask], c_exit)
        results["manual_varA_f10_p95_compressed"] = comp_metrics
        sharpes.append(float(comp_metrics["oos_sharpe"]))

    # Worst-case across Auto-TP and Manual Close at baseline f_perf=0.10
    pair = (results["auto_tp_varA_f10_p95"], results["manual_varA_f10_p95"])
    worst_n_eff = min(m["n_eff"] for m in pair)
    worst_bss = min(m["brier_skill_score"] for m in pair)
    worst_recall = min(m["target_recall"] for m in pair)
    worst_ev = min(m["realized_ev_mean"] for m in pair)
    worst_p05 = min(m["bootstrap_p05_ev"] for m in pair)

    rw_baseline = -0.0767
    passed = bool(
        worst_n_eff >= 200
        and np.isfinite(worst_bss) and worst_bss > 0.0
        and worst_recall > 0.25
        and np.isfinite(worst_ev) and worst_ev > rw_baseline
        and np.isfinite(worst_p05) and worst_p05 > -0.05
    )
    verdict = "GO_TO_GATE_1B" if passed else "KILL_OR_PIVOT_EXCHANGE"

    min_folds = min(len(c) for c in fold_sharpe_cols) if fold_sharpe_cols else 0
    pbo_val = (
        compute_pbo_from_matrix(np.column_stack([c[:min_folds] for c in fold_sharpe_cols]))
        if min_folds >= 2 and len(fold_sharpe_cols) >= 2
        else 1.0
    )

    summary = {
        "verdict": verdict,
        "n_events": n_ev,
        "median_leverage_star": float(np.median(levs)) if n_ev > 0 else 0.0,
        "mean_spacing_min": mean_spacing_min,
        "basis_stress_p95_bps": basis_stress_p95 * 10_000.0,
        "dsr_across_scenarios": deflated_sharpe_ratio(np.asarray(sharpes), 1, max(3, int(pair[1]["n_taken"]))),
        "pbo_across_scenarios": pbo_val,
        "scenarios": results,
    }

    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Gate 1a Pilot Report (BTCUSDT 30m +200% k=3.0)",
        "",
        f"- **Verdict:** `{verdict}`",
        f"- **CUSUM Events (after L* & 30m cooldown):** `{n_ev}` (`mean spacing = {mean_spacing_min:.1f} min`, `median L* = {summary['median_leverage_star']:.0f}x`)",
        f"- **Basis Stress p95 (Spot vs Futures 1m):** `{basis_stress_p95 * 10_000:.2f} bps`",
        f"- **DSR / PBO (across scenarios):** `DSR = {summary['dsr_across_scenarios']:.3f}`, `PBO = {pbo_val:.3f}`",
        "",
        "| Scenario | N_eff | Taken | BSS | Target Recall | Realized EV | Boot p05 EV | Unfiltered Tax EV (0% / net30 / gross30) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, m in results.items():
        t = m.get("unfiltered_tax_ev", {})
        tax_cell = (
            f"{t.get('zero', float('nan')):.4f} / {t.get('net_30', float('nan')):.4f} / {t.get('gross_30_no_offset', float('nan')):.4f}"
            if t else "n/a"
        )
        lines.append(
            f"| `{name}` | {m['n_eff']:.1f} | {m['n_taken']} | {m['brier_skill_score']:.4f} | "
            f"{m['target_recall']:.3f} | {m['realized_ev_mean']:.4f} | {m['bootstrap_p05_ev']:.4f} | {tax_cell} |"
        )
    (cfg.reports_dir / "gate1a_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if log_trials:
        append_trial_record(
            cfg.reports_dir / "trial_ledger.jsonl",
            {
                "trial_name": "gate1a_btc_30m_200pct_k3_unconditioned",
                "verdict": verdict,
                "n_events": n_ev,
                "n_eff": pair[1]["n_eff"],
                "bss": pair[1]["brier_skill_score"],
                "realized_ev_mean": pair[1]["realized_ev_mean"],
                "bootstrap_p05_ev": pair[1]["bootstrap_p05_ev"],
            },
        )
        if "manual_varA_f10_p95_compressed" in results:
            cm = results["manual_varA_f10_p95_compressed"]
            append_trial_record(
                cfg.reports_dir / "trial_ledger.jsonl",
                {
                    "trial_name": "gate1a_btc_30m_200pct_k3_compressed_atr40",
                    "n_eff": cm["n_eff"],
                    "bss": cm["brier_skill_score"],
                    "realized_ev_mean": cm["realized_ev_mean"],
                    "bootstrap_p05_ev": cm["bootstrap_p05_ev"],
                },
            )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gate 1a BTCUSDT 30m +200% pilot.")
    parser.add_argument("--end-month", default="2026-11")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()
    cfg = Gate1aConfig.default_12m_window(end_month=args.end_month)
    out = evaluate_gate1a(cfg, skip_download=args.skip_download)
    print(f"Gate 1a Verdict: {out['verdict']} (events={out['n_events']})")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run full test suite and commit**

Run: `cmd /c "uv run pytest -v"`
Expected: ALL tests pass (`16+ passed`).

Run: `cmd /c 'git add src/moon_copilot/run_gate1a.py tests/test_gate1a_e2e.py && git commit -m "feat: add Gate 1a end-to-end falsification runner and synthetic E2E test"'`

---

### Task 7: Execute Live Gate 1a Download & Falsification Run (`BTCUSDT` Months 1–9)

- [ ] **Step 1: Confirm `end_month` availability (last full calendar month on `data.binance.vision`)**

Verify `2026-11` (or latest completed month) resolves `200 OK` on `data.binance.vision` before running the full 9-month stream.

- [ ] **Step 2: Run Gate 1a runner**

Run: `cmd /c "uv run python -m moon_copilot.run_gate1a --end-month 2026-11"`
Expected: Streams 9 months of `BTCUSDT` Spot `1s`/`1m` + Futures `1m`/`fundingRate`/`daily/metrics` directly to compressed Parquet, runs all scenarios cleanly with zero holdout access, prints `GO_TO_GATE_1B` or `KILL_OR_PIVOT_EXCHANGE`, and writes `reports/gate1a_summary.md` and `reports/trial_ledger.jsonl`.
