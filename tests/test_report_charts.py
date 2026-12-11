from pathlib import Path
import numpy as np
import polars as pl
import pytest

from moon_copilot.config import Gate1aConfig
from moon_copilot.report_charts import generate_simulation_showcase


def _write_synthetic_5d_cache(cfg: Gate1aConfig) -> None:
    sym = cfg.symbol
    m = cfg.train_months[0]
    rng = np.random.default_rng(303)
    n_min = 5 * 1440
    start_ms = cfg.train_start_ms
    ts_1m = start_ms + np.arange(n_min, dtype=np.int64) * 60_000
    px_1m = 90_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.0012, size=n_min)))
    vol_1m = rng.uniform(20.0, 200.0, size=n_min)

    spot_1m = pl.DataFrame({
        "ts_ms": ts_1m, "close_ts_ms": ts_1m + 59_999,
        "open": px_1m, "high": px_1m * 1.002, "low": px_1m * 0.998, "close": px_1m,
        "volume": vol_1m, "taker_buy_base_vol": vol_1m * 0.5,
    })
    fut_1m = spot_1m.with_columns((pl.col("close") * 1.0002).alias("close"))

    n_sec = n_min * 60
    ts_1s = start_ms + np.arange(n_sec, dtype=np.int64) * 1000
    px_1s = np.repeat(px_1m, 60) * np.exp(rng.normal(0.0, 0.00025, size=n_sec))
    spot_1s = pl.DataFrame({
        "ts_ms": ts_1s,
        "open": px_1s,
        "high": px_1s * 1.0005,
        "low": px_1s * 0.9995,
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


def test_generate_simulation_showcase_creates_chart_report_and_trades_csv(tmp_path: Path):
    cfg = Gate1aConfig.default_12m_window(
        end_month="2026-11",
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
    )
    _write_synthetic_5d_cache(cfg)

    out = generate_simulation_showcase(cfg, sample_limit=25)
    png_path = cfg.reports_dir / "simulation_results.png"
    md_path = cfg.reports_dir / "SIMULATION_REPORT.md"
    csv_path = cfg.reports_dir / "simulation_trades_sample.csv"

    assert png_path.exists() and png_path.stat().st_size > 5000
    assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert md_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "simulation_results.png" in md_text
    assert "simulation_trades_sample.csv" in md_text

    assert csv_path.exists()
    sample_df = pl.read_csv(csv_path)
    assert 0 < sample_df.height <= 25
    assert "moon_net_pnl" in sample_df.columns
    assert "fut_maker_8bps_eq_pnl" in sample_df.columns
    assert out["n_events"] > 0


def test_generate_simulation_showcase_enforces_holdout_lock(tmp_path: Path):
    cfg = Gate1aConfig.default_12m_window(
        end_month="2026-11",
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
    )
    _write_synthetic_5d_cache(cfg)
    leak_path = cfg.data_dir / "spot_1m" / cfg.symbol / f"{cfg.holdout_months[0]}.parquet"
    pl.read_parquet(cfg.data_dir / "spot_1m" / cfg.symbol / f"{cfg.train_months[0]}.parquet").write_parquet(leak_path)

    with pytest.raises(ValueError, match="Holdout lock violated"):
        generate_simulation_showcase(cfg)
