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
    """Return breakout-safe integer leverage L*, or 0 (NO-TRADE) if below min_lev or zero/invalid vol."""
    if k <= 0.0:
        raise ValueError(f"k must be positive, got {k}")
    if min_lev <= 0 or max_lev < min_lev:
        raise ValueError(f"Invalid leverage bounds: min_lev={min_lev}, max_lev={max_lev}")
    if not (math.isfinite(sigma_short) and math.isfinite(sigma_24h)):
        return 0
    if sigma_short < 0.0 or sigma_24h < 0.0:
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
    if horizon_min <= 0:
        raise ValueError(f"horizon_min must be positive, got {horizon_min}")
    if leverage_k <= 0.0:
        raise ValueError(f"leverage_k must be positive, got {leverage_k}")
    if min_leverage <= 0 or max_leverage < min_leverage:
        raise ValueError(f"Invalid leverage bounds: min={min_leverage}, max={max_leverage}")
    if feed_latency_ms < 0 or oi_max_stale_ms < 0:
        raise ValueError(
            f"Watermarks must be non-negative: feed_latency_ms={feed_latency_ms}, oi_max_stale_ms={oi_max_stale_ms}"
        )

    short_win = max(60, 2 * horizon_min)
    scale_h = math.sqrt(horizon_min)

    prev_close = pl.col("close").shift(1)
    s = spot_1m.sort("ts_ms").with_columns(
        (pl.col("close_ts_ms") + 1 + feed_latency_ms).cast(pl.Int64).alias("decision_ts_ms"),
        pl.when(
            (pl.col("close") > 0.0)
            & (prev_close > 0.0)
            & pl.col("close").is_finite()
            & prev_close.is_finite()
        )
        .then((pl.col("close") / prev_close).log())
        .otherwise(None)
        .cast(pl.Float64)
        .alias("spot_ret_1m"),
        pl.max_horizontal(
            pl.col("high") - pl.col("low"),
            (pl.col("high") - prev_close).abs(),
            (pl.col("low") - prev_close).abs(),
        )
        .cast(pl.Float64)
        .alias("true_range"),
    )

    atr_15m_raw = pl.col("true_range").rolling_mean(window_size=15) / pl.col("close")
    s = s.with_columns(
        pl.col("spot_ret_1m").rolling_std(window_size=5).cast(pl.Float64).alias("rv_5m"),
        pl.col("spot_ret_1m").rolling_std(window_size=60).cast(pl.Float64).alias("rv_60m"),
        (pl.col("spot_ret_1m").rolling_std(window_size=short_win) * scale_h)
        .cast(pl.Float64)
        .alias("sigma_short"),
        (pl.col("spot_ret_1m").rolling_std(window_size=1440) * scale_h)
        .cast(pl.Float64)
        .alias("sigma_24h"),
        pl.col("spot_ret_1m").rolling_std(window_size=1440).cast(pl.Float64).alias("sigma_1m_24h"),
        pl.when(
            (pl.col("close") > 0.0)
            & pl.col("close").is_finite()
            & atr_15m_raw.is_finite()
        )
        .then(atr_15m_raw)
        .otherwise(None)
        .cast(pl.Float64)
        .alias("atr_15m_pct"),
        pl.col("close").ewm_mean(span=20 * 15, adjust=False).cast(pl.Float64).alias("ema_15m_proxy"),
    )

    prev_ema = pl.col("ema_15m_proxy").shift(45)
    s = (
        s.with_columns(
            pl.when(
                (pl.col("rv_60m") > 0.0)
                & pl.col("rv_60m").is_finite()
                & pl.col("rv_5m").is_finite()
            )
            .then(pl.col("rv_5m") / pl.col("rv_60m"))
            .otherwise(None)
            .cast(pl.Float64)
            .alias("rv_ratio_5m_60m"),
            pl.when(
                (prev_ema > 0.0)
                & prev_ema.is_finite()
                & (pl.col("ema_15m_proxy") > 0.0)
                & pl.col("ema_15m_proxy").is_finite()
            )
            .then((pl.col("ema_15m_proxy") - prev_ema) / prev_ema)
            .otherwise(None)
            .cast(pl.Float64)
            .alias("ema_slope_15m"),
            (pl.col("atr_15m_pct").rolling_rank(window_size=1440) / 1440.0)
            .cast(pl.Float64)
            .alias("atr_pct_rank_24h"),
        )
        .sort("decision_ts_ms")
    )

    f = (
        futures_1m.sort("ts_ms")
        .with_columns(
            (pl.col("close_ts_ms") + 1 + feed_latency_ms).cast(pl.Int64).alias("f_decision_ts_ms"),
            pl.col("volume").rolling_sum(window_size=5).cast(pl.Float64).alias("fut_vol_5m"),
            pl.col("taker_buy_base_vol")
            .rolling_sum(window_size=5)
            .cast(pl.Float64)
            .alias("fut_tbuy_5m"),
            pl.from_epoch(pl.col("ts_ms"), time_unit="ms").dt.hour().alias("utc_hour"),
        )
        .with_columns(
            pl.when(
                (pl.col("fut_vol_5m") > 0.0)
                & pl.col("fut_vol_5m").is_finite()
                & pl.col("fut_tbuy_5m").is_finite()
            )
            .then((2.0 * pl.col("fut_tbuy_5m") - pl.col("fut_vol_5m")) / pl.col("fut_vol_5m"))
            .otherwise(0.0)
            .cast(pl.Float64)
            .alias("signed_vol_imb_5m"),
            pl.when((pl.col("fut_vol_5m") >= 0.0) & pl.col("fut_vol_5m").is_finite())
            .then(pl.col("fut_vol_5m").log1p())
            .otherwise(None)
            .cast(pl.Float64)
            .alias("log_vol_5m"),
        )
        .with_columns(
            # Same-UTC-hour rolling 30-day (30 * 60 = 1800 1m bars) log-volume z-score
            pl.col("log_vol_5m")
            .rolling_mean(window_size=1800, min_samples=120)
            .over("utc_hour")
            .alias("_v_mean"),
            pl.col("log_vol_5m")
            .rolling_std(window_size=1800, min_samples=120)
            .over("utc_hour")
            .alias("_v_std"),
        )
        .with_columns(
            pl.when(
                pl.col("log_vol_5m").is_finite()
                & pl.col("_v_mean").is_finite()
                & pl.col("_v_std").is_finite()
                & (pl.col("_v_std") > 1e-9)
            )
            .then((pl.col("log_vol_5m") - pl.col("_v_mean")) / pl.col("_v_std"))
            .otherwise(0.0)
            .cast(pl.Float64)
            .alias("volume_shock_5m")
        )
        .select(
            [
                pl.col("f_decision_ts_ms"),
                pl.col("close").cast(pl.Float64).alias("fut_close"),
                "signed_vol_imb_5m",
                "volume_shock_5m",
            ]
        )
        .sort("f_decision_ts_ms")
    )

    merged = s.join_asof(
        f,
        left_on="decision_ts_ms",
        right_on="f_decision_ts_ms",
        strategy="backward",
        tolerance=120_000,
    ).with_columns(
        pl.when(
            pl.col("fut_close").is_finite()
            & (pl.col("close") > 0.0)
            & pl.col("close").is_finite()
        )
        .then((pl.col("fut_close") - pl.col("close")) / pl.col("close") * 10_000.0)
        .otherwise(None)
        .cast(pl.Float64)
        .alias("perp_spot_basis_bps")
    )

    # Funding rate z-score over 30 days (90 8-hour settlements), available strictly at ts_ms + feed_latency_ms
    fund = (
        funding.sort("ts_ms")
        .with_columns(
            (pl.col("ts_ms") + feed_latency_ms).cast(pl.Int64).alias("fund_avail_ms"),
            pl.col("funding_rate").rolling_mean(window_size=90, min_samples=20).alias("_f_mean"),
            pl.col("funding_rate").rolling_std(window_size=90, min_samples=20).alias("_f_std"),
        )
        .with_columns(
            pl.when(
                pl.col("funding_rate").is_finite()
                & pl.col("_f_mean").is_finite()
                & pl.col("_f_std").is_finite()
                & (pl.col("_f_std") > 1e-12)
            )
            .then((pl.col("funding_rate") - pl.col("_f_mean")) / pl.col("_f_std"))
            .otherwise(0.0)
            .cast(pl.Float64)
            .alias("funding_rate_z30d")
        )
        .select(["fund_avail_ms", "funding_rate_z30d"])
        .sort("fund_avail_ms")
    )

    merged = merged.join_asof(
        fund,
        left_on="decision_ts_ms",
        right_on="fund_avail_ms",
        strategy="backward",
    )

    # Metrics OI 15m % change with strict LOCF <= oi_max_stale_ms and zero-OI division guard
    prev_oi = pl.col("sum_open_interest").shift(3)
    oi_step_ms = pl.col("available_ts_ms") - pl.col("available_ts_ms").shift(1)
    oi_span_ms = pl.col("available_ts_ms") - pl.col("available_ts_ms").shift(3)
    max_step_ms = max(oi_max_stale_ms, 300_000)
    met = (
        metrics.sort("available_ts_ms")
        .with_columns(
            pl.col("available_ts_ms").cast(pl.Int64),
            oi_step_ms.rolling_max(window_size=3).alias("_oi_max_step_ms"),
        )
        .with_columns(
            pl.when(
                (prev_oi > 0.0)
                & prev_oi.is_finite()
                & pl.col("sum_open_interest").is_finite()
                & (pl.col("_oi_max_step_ms") <= max_step_ms)
                & (oi_span_ms <= oi_max_stale_ms + 900_000)
            )
            .then((pl.col("sum_open_interest") - prev_oi) / prev_oi)
            .otherwise(None)
            .cast(pl.Float64)
            .alias("oi_change_15m_pct"),
        )
        .select(["available_ts_ms", "oi_change_15m_pct"])
    )

    merged = merged.join_asof(
        met,
        left_on="decision_ts_ms",
        right_on="available_ts_ms",
        strategy="backward",
        tolerance=oi_max_stale_ms,
    )

    sig_s = merged["sigma_short"].to_numpy()
    sig_24 = merged["sigma_24h"].to_numpy()
    lev_arr = np.array(
        [
            compute_leverage_star(float(a), float(b), leverage_k, min_leverage, max_leverage)
            for a, b in zip(sig_s.tolist(), sig_24.tolist())
        ],
        dtype=np.int32,
    )

    return merged.with_columns(
        pl.when(pl.col("sigma_short").is_finite() & pl.col("sigma_24h").is_finite())
        .then(pl.max_horizontal("sigma_short", "sigma_24h"))
        .otherwise(None)
        .cast(pl.Float64)
        .alias("sigma_safe"),
        pl.Series("leverage_star", lev_arr, dtype=pl.Int32),
        pl.col("close").cast(pl.Float64).alias("ref_close"),
    ).select(
        [
            "decision_ts_ms",
            "ref_close",
            "atr_15m_pct",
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
        ]
    )
