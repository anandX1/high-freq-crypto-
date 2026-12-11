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


def test_locked_gate1a_defaults_and_12m_partition():
    cfg = Gate1aConfig.default_12m_window(end_month="2026-11")
    assert cfg.symbol == "BTCUSDT"
    assert cfg.horizon_min == 30
    assert cfg.target_g == 2.0
    assert cfg.leverage_k == 3.0
    assert cfg.min_leverage == 5
    assert cfg.max_leverage == 100
    assert cfg.fee_open == 0.01
    assert cfg.cusum_c == 2.5
    assert cfg.feed_latency_ms == 500
    assert cfg.oi_ingest_margin_ms == 10_000
    assert cfg.oi_max_stale_ms == 1_800_000
    assert len(cfg.train_months) == 9
    assert cfg.train_months[0] == "2025-12"
    assert cfg.train_months[-1] == "2026-08"
    assert cfg.holdout_months == ("2026-09", "2026-10", "2026-11")
    assert cfg.train_end_ms == cfg.holdout_start_ms - 1
