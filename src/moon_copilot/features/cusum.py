from __future__ import annotations

import math

import numpy as np
import polars as pl

from moon_copilot.config import LOCKED_FEATURES


def compute_mean_spacing_min(events: pl.DataFrame) -> float:
    """Return mean inter-event spacing in minutes across sorted CUSUM decision timestamps."""
    if events.height < 2:
        return float("nan")
    diffs_ms = events["decision_ts_ms"].sort().diff().drop_nulls().to_numpy()
    return float(np.mean(diffs_ms) / 60_000.0)


def sample_cusum_events(
    panel: pl.DataFrame,
    horizon_min: int = 30,
    cusum_c: float = 2.5,
    cooldown_min: int = 30,
    include_atr: bool = False,
) -> pl.DataFrame:
    """Horizon-scaled two-sided CUSUM sampler with strict per-side cooldown and side-aligned features."""
    if horizon_min <= 0:
        raise ValueError(f"horizon_min must be positive, got {horizon_min}")
    if cusum_c <= 0.0:
        raise ValueError(f"cusum_c must be positive, got {cusum_c}")
    if cooldown_min < 0:
        raise ValueError(f"cooldown_min must be non-negative, got {cooldown_min}")

    base_cols = [
        "decision_ts_ms",
        "side",
        "leverage_star",
        "ref_close",
        "sigma_short",
        "sigma_24h",
        "sigma_safe",
    ]
    if include_atr:
        if "atr_15m_pct" not in panel.columns:
            raise ValueError("include_atr=True requires 'atr_15m_pct' column in panel")
        base_cols.append("atr_15m_pct")

    ordered = panel.sort("decision_ts_ms")
    ts = ordered["decision_ts_ms"].to_numpy()
    rets = ordered["spot_ret_1m"].to_numpy()
    sig1m = ordered["sigma_1m_24h"].to_numpy()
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
            s_pos = 0.0
            s_neg = 0.0
            continue
        h = cusum_c * sig * scale
        s_pos = max(0.0, s_pos + r)
        s_neg = min(0.0, s_neg + r)

        if s_pos >= h:
            s_pos = 0.0
            if int(ts[i]) - last_long_ms >= cooldown_ms:
                indices.append(i)
                sides.append(1)
                last_long_ms = int(ts[i])
        if s_neg <= -h:
            s_neg = 0.0
            if int(ts[i]) - last_short_ms >= cooldown_ms:
                indices.append(i)
                sides.append(-1)
                last_short_ms = int(ts[i])

    if not indices:
        schema = {
            "decision_ts_ms": pl.Int64,
            "side": pl.Int8,
            "leverage_star": pl.Int32,
            "ref_close": pl.Float64,
            "sigma_short": pl.Float64,
            "sigma_24h": pl.Float64,
            "sigma_safe": pl.Float64,
            **({"atr_15m_pct": pl.Float64} if include_atr else {}),
            **{name: pl.Float64 for name in LOCKED_FEATURES},
        }
        return pl.DataFrame(schema=schema)

    side_f = pl.col("side").cast(pl.Float64)
    picked = ordered[indices].with_columns(pl.Series("side", sides, dtype=pl.Int8))
    if include_atr:
        picked = picked.with_columns(pl.col("atr_15m_pct").cast(pl.Float64))
    return picked.with_columns(
        (pl.col("ema_slope_15m") * side_f).alias("ema_slope_15m_aligned"),
        (pl.col("signed_vol_imb_5m") * side_f).alias("signed_vol_imb_5m_aligned"),
        (pl.col("perp_spot_basis_bps") * side_f).alias("perp_spot_basis_bps_aligned"),
        (pl.col("funding_rate_z30d") * side_f).alias("funding_rate_z30d_aligned"),
    ).select([*base_cols, *LOCKED_FEATURES])
