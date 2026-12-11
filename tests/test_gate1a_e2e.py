from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from moon_copilot.config import Gate1aConfig
from moon_copilot.run_gate1a import evaluate_gate1a, main


def _write_synthetic_gate1a_dataset(
    cfg: Gate1aConfig,
    n_days: int = 5,
    seed: int = 101,
    high_vol_burst: bool = False,
) -> None:
    sym = cfg.symbol
    month = cfg.train_months[0]
    rng = np.random.default_rng(seed)

    n_min = n_days * 1440
    start_ms = cfg.train_start_ms
    ts_1m = start_ms + np.arange(n_min, dtype=np.int64) * 60_000
    rets_1m = rng.normal(0.0, 0.001, size=n_min)
    if high_vol_burst and n_min >= 3000:
        # Inject an extreme volatility burst over 120 minutes so sigma_short triggers NO-TRADE (L* = 0)
        # while 24h volatility stays moderate, differentiating sigma_short vs sigma_24h vs sigma_safe.
        burst = np.tile([0.025, -0.025], 60)
        rets_1m[2200:2320] = burst

    px_1m = 90_000.0 * np.exp(np.cumsum(rets_1m))
    vol_1m = rng.uniform(20.0, 200.0, size=n_min)

    spot_1m = pl.DataFrame(
        {
            "ts_ms": ts_1m,
            "close_ts_ms": ts_1m + 59_999,
            "open": px_1m,
            "high": px_1m * 1.001,
            "low": px_1m * 0.999,
            "close": px_1m,
            "volume": vol_1m,
            "taker_buy_base_vol": vol_1m * 0.5,
        }
    )
    fut_1m = spot_1m.with_columns((pl.col("close") * 1.0002).alias("close"))

    n_sec = n_min * 60
    ts_1s = start_ms + np.arange(n_sec, dtype=np.int64) * 1000
    px_1s = np.repeat(px_1m, 60) * np.exp(rng.normal(0.0, 0.0002, size=n_sec))
    spot_1s = pl.DataFrame(
        {
            "ts_ms": ts_1s,
            "open": px_1s,
            "high": px_1s * 1.0003,
            "low": px_1s * 0.9997,
            "close": px_1s,
        }
    )

    fund_ts = start_ms + np.arange(0, n_min, 480, dtype=np.int64) * 60_000
    funding = pl.DataFrame(
        {
            "ts_ms": fund_ts,
            "funding_rate": rng.normal(0.0001, 0.00003, size=len(fund_ts)),
        }
    )
    met_ts = start_ms + np.arange(0, n_min, 5, dtype=np.int64) * 60_000
    metrics = pl.DataFrame(
        {
            "ts_ms": met_ts,
            "available_ts_ms": met_ts + 310_000,
            "sum_open_interest": 80_000.0 + np.cumsum(rng.normal(0.0, 25.0, size=len(met_ts))),
        }
    )

    for sub, df in (
        ("spot_1m", spot_1m),
        ("futures_1m", fut_1m),
        ("spot_1s", spot_1s),
        ("funding", funding),
        ("metrics", metrics),
    ):
        p = cfg.data_dir / sub / sym / f"{month}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(p)


def test_gate1a_end_to_end_pipeline_on_synthetic_parquet(tmp_path: Path):
    cfg = Gate1aConfig.default_12m_window(
        end_month="2026-11",
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
    )
    _write_synthetic_gate1a_dataset(cfg, n_days=5, seed=101)

    summary = evaluate_gate1a(cfg, skip_download=True, log_trials=True)

    assert summary["verdict"] in {"GO_TO_GATE_1B", "KILL_OR_PIVOT_EXCHANGE"}
    assert summary["n_events"] > 0
    assert summary["n_cusum_raw"] >= summary["n_events"]
    assert 0.0 <= summary["pbo_across_scenarios"] <= 1.0
    assert 0.0 <= summary["dsr_across_scenarios"] <= 1.0
    assert summary["basis_stress_p95_bps"] == pytest.approx(2.0, abs=0.2)

    expected_scenarios = {
        "auto_tp_varA_f10_p95",
        "auto_tp_varB_f10_p95",
        "manual_varA_f10_p95",
        "manual_varB_f10_p95",
        "manual_varB_f15_p95",
        "manual_varA_f20_10s",
    }
    assert expected_scenarios.issubset(set(summary["scenarios"].keys()))
    for sc_name in expected_scenarios:
        sc = summary["scenarios"][sc_name]
        assert set(sc["unfiltered_tax_ev"].keys()) == {"zero", "net_30", "gross_30_no_offset"}

    assert set(summary["leverage_sensitivity"].keys()) == {
        "sigma_short",
        "sigma_24h",
        "sigma_safe",
    }
    for key in ("sigma_short", "sigma_24h", "sigma_safe"):
        entry = summary["leverage_sensitivity"][key]
        assert 0.0 <= entry["no_trade_pct"] <= 100.0
        assert entry["median_leverage_star"] >= 0.0

    summary_path = cfg.reports_dir / "gate1a_summary.md"
    ledger_path = cfg.reports_dir / "trial_ledger.jsonl"
    assert summary_path.exists()
    assert ledger_path.exists()

    summary_md = summary_path.read_text(encoding="utf-8")
    for token in (
        "sigma_short",
        "sigma_24h",
        "sigma_safe",
        "% NO-TRADE",
        "DSR",
        "PBO",
        "auto_tp_varA_f10_p95",
        "manual_varA_f10_p95",
        "Unfiltered Tax EV",
    ):
        assert token in summary_md

    ledger_lines = [
        json.loads(line)
        for line in ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(ledger_lines) >= 1
    assert ledger_lines[0]["trial_id"] == 1
    assert ledger_lines[0]["trial_name"] == "gate1a_btc_30m_200pct_k3_unconditioned"


@pytest.mark.parametrize("leak_subdir", ["spot_1m", "futures_1m", "spot_1s", "funding", "metrics"])
def test_gate1a_rejects_holdout_leak_in_parquet_files(tmp_path: Path, leak_subdir: str):
    cfg = Gate1aConfig.default_12m_window(
        end_month="2026-11",
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
    )
    _write_synthetic_gate1a_dataset(cfg, n_days=1, seed=7)

    # Inject a timestamp >= holdout_start_ms into an existing parquet file in data/
    pq_path = cfg.data_dir / leak_subdir / cfg.symbol / f"{cfg.train_months[0]}.parquet"
    df = pl.read_parquet(pq_path)
    leaked_row = df.tail(1).with_columns(pl.lit(cfg.holdout_start_ms).cast(pl.Int64).alias("ts_ms"))
    if "close_ts_ms" in df.columns:
        leaked_row = leaked_row.with_columns(
            pl.lit(cfg.holdout_start_ms + 59_999).cast(pl.Int64).alias("close_ts_ms")
        )
    if "available_ts_ms" in df.columns:
        leaked_row = leaked_row.with_columns(
            pl.lit(cfg.holdout_start_ms + 310_000).cast(pl.Int64).alias("available_ts_ms")
        )
    pl.concat([df, leaked_row]).write_parquet(pq_path)

    with pytest.raises(ValueError, match="Holdout lock violated"):
        evaluate_gate1a(cfg, skip_download=True, log_trials=False)

    assert not (cfg.reports_dir / "gate1a_summary.md").exists()
    assert not (cfg.reports_dir / "trial_ledger.jsonl").exists()


def test_gate1a_logs_no_trade_sensitivity_across_vol_estimators_and_cli(tmp_path: Path, capsys):
    cfg = Gate1aConfig.default_12m_window(
        end_month="2026-11",
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
    )
    _write_synthetic_gate1a_dataset(cfg, n_days=5, seed=202, high_vol_burst=True)

    summary = evaluate_gate1a(cfg, skip_download=True, log_trials=False)
    assert not (cfg.reports_dir / "trial_ledger.jsonl").exists()

    sens = summary["leverage_sensitivity"]
    # High-vol burst drives sigma_short NO-TRADE > 0, and sigma_safe >= max(sigma_short, sigma_24h)
    assert sens["sigma_short"]["no_trade_pct"] > 0.0
    assert sens["sigma_safe"]["no_trade_pct"] >= sens["sigma_short"]["no_trade_pct"]
    assert sens["sigma_safe"]["no_trade_pct"] >= sens["sigma_24h"]["no_trade_pct"]
    assert sens["sigma_safe"]["median_leverage_star"] <= sens["sigma_24h"]["median_leverage_star"]

    exit_code = main(
        [
            "--end-month",
            "2026-11",
            "--data-dir",
            str(cfg.data_dir),
            "--reports-dir",
            str(cfg.reports_dir),
            "--skip-download",
            "--no-log-trials",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Gate 1a Verdict:" in captured.out
    assert not (cfg.reports_dir / "trial_ledger.jsonl").exists()


def test_gate1a_rejects_holdout_month_filename_and_handles_zero_events_cleanly(tmp_path: Path):
    # 1. Holdout month filename inside data/ must be rejected immediately
    cfg_leak = Gate1aConfig.default_12m_window(
        end_month="2026-11",
        data_dir=tmp_path / "leak_data",
        reports_dir=tmp_path / "leak_reports",
    )
    _write_synthetic_gate1a_dataset(cfg_leak, n_days=1, seed=11)
    src_pq = cfg_leak.data_dir / "spot_1m" / cfg_leak.symbol / f"{cfg_leak.train_months[0]}.parquet"
    holdout_pq = cfg_leak.data_dir / "spot_1m" / cfg_leak.symbol / f"{cfg_leak.holdout_months[0]}.parquet"
    holdout_pq.write_bytes(src_pq.read_bytes())

    with pytest.raises(ValueError, match="Holdout lock violated"):
        evaluate_gate1a(cfg_leak, skip_download=True, log_trials=False)

    # 2. Zero-trigger flat market (n_events == 0) completes cleanly with KILL_OR_PIVOT_EXCHANGE and no warnings
    cfg_flat = Gate1aConfig.default_12m_window(
        end_month="2026-11",
        data_dir=tmp_path / "flat_data",
        reports_dir=tmp_path / "flat_reports",
    )
    _write_synthetic_gate1a_dataset(cfg_flat, n_days=1, seed=12)
    flat_spot_1m = pl.read_parquet(
        cfg_flat.data_dir / "spot_1m" / cfg_flat.symbol / f"{cfg_flat.train_months[0]}.parquet"
    ).with_columns(
        pl.lit(90_000.0).alias("open"),
        pl.lit(90_000.0).alias("high"),
        pl.lit(90_000.0).alias("low"),
        pl.lit(90_000.0).alias("close"),
    )
    flat_spot_1m.write_parquet(
        cfg_flat.data_dir / "spot_1m" / cfg_flat.symbol / f"{cfg_flat.train_months[0]}.parquet"
    )

    flat_summary = evaluate_gate1a(cfg_flat, skip_download=True, log_trials=True)
    assert flat_summary["verdict"] == "KILL_OR_PIVOT_EXCHANGE"
    assert flat_summary["n_events"] == 0
    assert flat_summary["pbo_across_scenarios"] == pytest.approx(1.0)
    assert flat_summary["dsr_across_scenarios"] == pytest.approx(0.0)
    assert (cfg_flat.reports_dir / "gate1a_summary.md").exists()
    assert (cfg_flat.reports_dir / "trial_ledger.jsonl").exists()

