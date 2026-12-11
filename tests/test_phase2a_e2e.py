from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from moon_copilot.config import Gate1aConfig
from moon_copilot.run_phase2a import evaluate_phase2a, main


def _write_synthetic_phase2a_cache(
    cfg: Gate1aConfig,
    n_days: int = 5,
    seed: int = 202,
    ret_std: float = 0.0012,
    bar_spread: float = 0.0015,
    vol_regime_shift: bool = False,
) -> None:
    sym = cfg.symbol
    month = cfg.train_months[0]
    rng = np.random.default_rng(seed)

    n_min = n_days * 1440
    start_ms = cfg.train_start_ms
    ts_1m = start_ms + np.arange(n_min, dtype=np.int64) * 60_000
    rets_1m = rng.normal(0.0, ret_std, size=n_min)
    spread_1m = np.full(n_min, bar_spread, dtype=np.float64)
    if vol_regime_shift and n_min >= 2880:
        # Gently tapering intrabar wick range places most trailing 15m ATRs in the bottom 40% of their
        # 24h rolling rank while keeping close-to-close CUSUM trigger frequency and fee clearance intact.
        spread_1m = np.linspace(bar_spread * 2.5, bar_spread * 0.85, n_min)
    px_1m = 90_000.0 * np.exp(np.cumsum(rets_1m))
    vol_1m = rng.uniform(20.0, 200.0, size=n_min)

    spot_1m = pl.DataFrame(
        {
            "ts_ms": ts_1m,
            "close_ts_ms": ts_1m + 59_999,
            "open": px_1m,
            "high": px_1m * (1.0 + spread_1m),
            "low": px_1m * (1.0 - spread_1m),
            "close": px_1m,
            "volume": vol_1m,
            "taker_buy_base_vol": vol_1m * 0.5,
        }
    )
    fut_1m = spot_1m.with_columns((pl.col("close") * 1.0002).alias("close"))

    n_sec = n_min * 60
    ts_1s = start_ms + np.arange(n_sec, dtype=np.int64) * 1000
    sec_noise = np.exp(rng.normal(0.0, ret_std * 0.2, size=n_sec)) if ret_std > 0 else np.ones(n_sec)
    px_1s = np.repeat(px_1m, 60) * sec_noise
    sec_spread = bar_spread * 0.25
    spot_1s = pl.DataFrame(
        {
            "ts_ms": ts_1s,
            "open": px_1s,
            "high": px_1s * (1.0 + sec_spread),
            "low": px_1s * (1.0 - sec_spread),
            "close": px_1s,
        }
    )

    fund_ts = start_ms + np.arange(0, n_min, 480, dtype=np.int64) * 60_000
    funding = pl.DataFrame(
        {
            "ts_ms": fund_ts,
            "funding_rate": np.full(len(fund_ts), 0.0001, dtype=np.float64),
        }
    )
    met_ts = start_ms + np.arange(0, n_min, 5, dtype=np.int64) * 60_000
    metrics = pl.DataFrame(
        {
            "ts_ms": met_ts,
            "available_ts_ms": met_ts + 310_000,
            "sum_open_interest": 80_000.0 + np.cumsum(rng.normal(0.0, 20.0, size=len(met_ts))),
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


def test_phase2a_end_to_end_pipeline_and_reports(tmp_path: Path):
    cfg = Gate1aConfig.default_12m_window(
        end_month="2026-11",
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
    )
    _write_synthetic_phase2a_cache(cfg, n_days=5, seed=202, vol_regime_shift=True)

    summary = evaluate_phase2a(cfg, log_trials=True)
    assert summary["verdict"] in {"GO_TO_PHASE_2B", "KILL_1M_FEATURES_NEED_ORDERBOOK"}
    assert summary["n_events"] > 0
    assert 0.0 <= summary["dsr_across_scenarios"] <= 1.0
    assert 0.0 <= summary["dsr_cfgA"] <= 1.0
    assert 0.0 <= summary["dsr_cfgB"] <= 1.0
    assert 0.0 <= summary["pbo_across_scenarios"] <= 1.0
    assert summary["basis_stress_p95_bps"] == pytest.approx(2.0, abs=0.2)

    expected_scenarios = {
        "cfgA_2to1_maker_8bps_1s",
        "cfgA_2to1_taker_14bps_1s",
        "cfgA_2to1_taker_14bps_2s",
        "cfgA_2to1_stress_20bps_1s",
        "cfgA_2to1_taker_14bps_basis_stress",
        "cfgB_1to1_maker_8bps_1s",
        "cfgB_1to1_taker_14bps_1s",
        "cfgB_1to1_taker_14bps_2s",
        "cfgA_2to1_taker_14bps_1s_compressed",
    }
    assert expected_scenarios.issubset(set(summary["scenarios"].keys()))
    for sc_name in expected_scenarios:
        sc = summary["scenarios"][sc_name]
        assert "unfiltered_ev" in sc
        assert "median_notional_lev" in sc
        assert "no_trade_pct" in sc
        assert "dsr_across_scenarios" in sc
        assert 0.0 <= sc["no_trade_pct"] <= 100.0
        assert 0.0 <= sc["dsr_across_scenarios"] <= 1.0
        if sc["n_events"] > 0:
            assert 1.0 <= sc["median_notional_lev"] <= 5.0
            assert math.isfinite(sc["unfiltered_ev"])

    summary_path = cfg.reports_dir / "phase2a_summary.md"
    ledger_path = cfg.reports_dir / "trial_ledger.jsonl"
    assert summary_path.exists()
    assert ledger_path.exists()

    summary_md = summary_path.read_text(encoding="utf-8")
    for token in (
        "Phase 2a Perpetual Futures Pilot Report",
        "DSR",
        "PBO",
        "% NO-TRADE",
        "Med Lev",
        "Unfiltered EV",
        "cfgA_2to1_taker_14bps_1s",
        "cfgB_1to1_taker_14bps_1s",
    ):
        assert token in summary_md

    ledger_records = [
        json.loads(line)
        for line in ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    logged_names = {r["trial_name"] for r in ledger_records}
    assert "phase2a_cfgA_2to1_taker_14bps_1s" in logged_names
    assert "phase2a_cfgB_1to1_taker_14bps_1s" in logged_names
    assert "phase2a_cfgA_2to1_taker_14bps_1s_compressed" in logged_names
    assert [r["trial_id"] for r in ledger_records] == [1, 2, 3]

    for rec in ledger_records:
        for field in (
            "dsr_across_scenarios",
            "pbo_across_scenarios",
            "unfiltered_ev",
            "median_notional_lev",
            "no_trade_pct",
        ):
            assert field in rec


def test_phase2a_rejects_holdout_month_leak(tmp_path: Path):
    cfg = Gate1aConfig.default_12m_window(
        end_month="2026-11",
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
    )
    _write_synthetic_phase2a_cache(cfg, n_days=1, seed=11)
    leak_path = cfg.data_dir / "spot_1m" / cfg.symbol / f"{cfg.holdout_months[0]}.parquet"
    pl.read_parquet(
        cfg.data_dir / "spot_1m" / cfg.symbol / f"{cfg.train_months[0]}.parquet"
    ).write_parquet(leak_path)

    with pytest.raises(ValueError, match="Holdout lock violated"):
        evaluate_phase2a(cfg, log_trials=False)

    assert not (cfg.reports_dir / "phase2a_summary.md").exists()
    assert not (cfg.reports_dir / "trial_ledger.jsonl").exists()


@pytest.mark.parametrize("leak_subdir", ["spot_1m", "futures_1m", "spot_1s", "funding", "metrics"])
def test_phase2a_rejects_holdout_timestamp_leak(tmp_path: Path, leak_subdir: str):
    cfg = Gate1aConfig.default_12m_window(
        end_month="2026-11",
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
    )
    _write_synthetic_phase2a_cache(cfg, n_days=1, seed=19)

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
        evaluate_phase2a(cfg, log_trials=False)

    assert not (cfg.reports_dir / "phase2a_summary.md").exists()
    assert not (cfg.reports_dir / "trial_ledger.jsonl").exists()


def test_phase2a_cli_entrypoint_end_month(tmp_path: Path, capsys):
    cfg = Gate1aConfig.default_12m_window(
        end_month="2026-09",
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
    )
    _write_synthetic_phase2a_cache(cfg, n_days=5, seed=303)

    exit_code = main(
        [
            "--end-month",
            "2026-09",
            "--data-dir",
            str(cfg.data_dir),
            "--reports-dir",
            str(cfg.reports_dir),
            "--no-log-trials",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Phase 2a Verdict:" in captured.out
    assert (cfg.reports_dir / "phase2a_summary.md").exists()
    assert not (cfg.reports_dir / "trial_ledger.jsonl").exists()

    proc = subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            "-m",
            "moon_copilot.run_phase2a",
            "--end-month",
            "2026-09",
            "--data-dir",
            str(cfg.data_dir),
            "--reports-dir",
            str(cfg.reports_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Phase 2a Verdict:" in proc.stdout
    ledger_path = cfg.reports_dir / "trial_ledger.jsonl"
    assert ledger_path.exists()
    records = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert {r["trial_name"] for r in records} >= {
        "phase2a_cfgA_2to1_taker_14bps_1s",
        "phase2a_cfgB_1to1_taker_14bps_1s",
    }


def test_phase2a_zero_events_and_all_subfee_atr_skips_edge_safety(tmp_path: Path):
    # 1. Zero CUSUM events (completely flat price) completes cleanly with no warnings.
    cfg_flat = Gate1aConfig.default_12m_window(
        end_month="2026-11",
        data_dir=tmp_path / "flat_data",
        reports_dir=tmp_path / "flat_reports",
    )
    _write_synthetic_phase2a_cache(cfg_flat, n_days=1, seed=12, ret_std=0.0, bar_spread=0.0)
    flat_summary = evaluate_phase2a(cfg_flat, log_trials=True)

    assert flat_summary["verdict"] == "KILL_1M_FEATURES_NEED_ORDERBOOK"
    assert flat_summary["n_events"] == 0
    assert flat_summary["dsr_across_scenarios"] == pytest.approx(0.0)
    assert flat_summary["dsr_cfgA"] == pytest.approx(0.0)
    assert flat_summary["dsr_cfgB"] == pytest.approx(0.0)
    assert flat_summary["pbo_across_scenarios"] == pytest.approx(1.0)
    assert (cfg_flat.reports_dir / "phase2a_summary.md").exists()
    assert (cfg_flat.reports_dir / "trial_ledger.jsonl").exists()

    # 2. Positive CUSUM events where 100% of events have sub-fee ATR (all skipped by futures_sim).
    cfg_subfee = Gate1aConfig.default_12m_window(
        end_month="2026-11",
        data_dir=tmp_path / "subfee_data",
        reports_dir=tmp_path / "subfee_reports",
    )
    _write_synthetic_phase2a_cache(
        cfg_subfee, n_days=5, seed=77, ret_std=0.00005, bar_spread=0.0
    )
    subfee_summary = evaluate_phase2a(cfg_subfee, log_trials=True)

    assert subfee_summary["n_events"] > 0
    assert subfee_summary["verdict"] == "KILL_1M_FEATURES_NEED_ORDERBOOK"
    assert subfee_summary["dsr_cfgA"] == pytest.approx(0.0)
    assert subfee_summary["dsr_cfgB"] == pytest.approx(0.0)
    assert subfee_summary["pbo_across_scenarios"] == pytest.approx(1.0)

    for sc_key in ("cfgA_2to1_taker_14bps_1s", "cfgB_1to1_taker_14bps_1s"):
        sc = subfee_summary["scenarios"][sc_key]
        assert sc["n_events"] == 0
        assert sc["no_trade_pct"] == pytest.approx(100.0)
        assert sc["median_notional_lev"] == pytest.approx(0.0)
        assert math.isnan(sc["unfiltered_ev"])
        assert sc["dsr_across_scenarios"] == pytest.approx(0.0)
