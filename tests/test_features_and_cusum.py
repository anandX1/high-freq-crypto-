import numpy as np
import polars as pl
import pytest

from moon_copilot.config import LOCKED_FEATURES
from moon_copilot.features.cusum import sample_cusum_events
from moon_copilot.features.pit_features import build_1m_feature_panel, compute_leverage_star


def _synthetic_market_tables(
    n_mins: int = 3000,
    flat_tail_start: int | None = None,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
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
    tbuy = vol * rng.uniform(0.35, 0.65, size=n_mins)
    if flat_tail_start is not None:
        vol[flat_tail_start:] = 0.0
        tbuy[flat_tail_start:] = 0.0

    spot_1m = pl.DataFrame(
        {
            "ts_ms": ts_ms,
            "close_ts_ms": close_ts_ms,
            "open": prices,
            "high": highs,
            "low": lows,
            "close": prices,
            "volume": vol,
            "taker_buy_base_vol": tbuy,
        }
    )
    fut_1m = pl.DataFrame(
        {
            "ts_ms": ts_ms,
            "close_ts_ms": close_ts_ms,
            "open": prices * 1.0003,
            "high": highs * 1.0003,
            "low": lows * 1.0003,
            "close": prices * 1.0003,
            "volume": vol * 1.5,
            "taker_buy_base_vol": tbuy * 1.5,
        }
    )
    fund_ts = base_ms + np.arange(0, n_mins, 480, dtype=np.int64) * 60_000
    funding = pl.DataFrame(
        {
            "ts_ms": fund_ts,
            "funding_rate": rng.normal(0.0001, 0.00005, size=len(fund_ts)),
        }
    )
    met_ts = base_ms + np.arange(0, n_mins, 5, dtype=np.int64) * 60_000
    metrics = pl.DataFrame(
        {
            "ts_ms": met_ts,
            "available_ts_ms": met_ts + 310_000,
            "sum_open_interest": 80_000.0 + np.cumsum(rng.normal(0.0, 50.0, size=len(met_ts))),
        }
    )
    return spot_1m, fut_1m, funding, metrics


def test_leverage_star_no_clip_up_and_zero_vol_returns_no_trade():
    # High volatility -> raw leverage 3 < 5 -> must return 0 (NO-TRADE), NEVER 5
    assert compute_leverage_star(sigma_short=0.08, sigma_24h=0.09, k=3.0, min_lev=5, max_lev=100) == 0
    assert compute_leverage_star(sigma_short=0.07, sigma_24h=0.07, k=3.0, min_lev=5, max_lev=100) == 0
    assert compute_leverage_star(sigma_short=0.06, sigma_24h=0.06, k=3.0, min_lev=5, max_lev=100) == 5

    # Zero, negative, or non-finite volatility -> safe NO-TRADE (0), no ZeroDivisionError
    assert compute_leverage_star(sigma_short=0.0, sigma_24h=0.0, k=3.0, min_lev=5, max_lev=100) == 0
    assert compute_leverage_star(sigma_short=-0.01, sigma_24h=0.005, k=3.0, min_lev=5, max_lev=100) == 0
    assert compute_leverage_star(sigma_short=float("nan"), sigma_24h=0.005, k=3.0, min_lev=5, max_lev=100) == 0
    assert compute_leverage_star(sigma_short=0.005, sigma_24h=float("inf"), k=3.0, min_lev=5, max_lev=100) == 0

    # Breakout-safe max: uses max(sigma_short, sigma_24h) in both orders -> floor(1/(3*0.005)) = 66
    assert compute_leverage_star(sigma_short=0.001, sigma_24h=0.005, k=3.0, min_lev=5, max_lev=100) == 66
    assert compute_leverage_star(sigma_short=0.005, sigma_24h=0.001, k=3.0, min_lev=5, max_lev=100) == 66

    # Very low vol -> capped at max_lev = 100
    assert compute_leverage_star(sigma_short=0.001, sigma_24h=0.001, k=3.0, min_lev=5, max_lev=100) == 100


def test_zero_vol_flat_price_and_zero_variance_zscores_and_ema_slope_guard():
    n_mins = 2000
    base_ms = 1_767_225_600_000
    ts_ms = base_ms + np.arange(n_mins, dtype=np.int64) * 60_000
    close_ts_ms = ts_ms + 59_999

    flat_spot = pl.DataFrame(
        {
            "ts_ms": ts_ms,
            "close_ts_ms": close_ts_ms,
            "open": np.full(n_mins, 90_000.0),
            "high": np.full(n_mins, 90_000.0),
            "low": np.full(n_mins, 90_000.0),
            "close": np.full(n_mins, 90_000.0),
            "volume": np.zeros(n_mins),
            "taker_buy_base_vol": np.zeros(n_mins),
        }
    )
    flat_fut = flat_spot.clone()
    fund_ts = base_ms + np.arange(0, n_mins, 480, dtype=np.int64) * 60_000
    flat_fund = pl.DataFrame(
        {
            "ts_ms": fund_ts,
            "funding_rate": np.full(len(fund_ts), 0.0001),
        }
    )
    met_ts = base_ms + np.arange(0, n_mins, 5, dtype=np.int64) * 60_000
    flat_met = pl.DataFrame(
        {
            "ts_ms": met_ts,
            "available_ts_ms": met_ts + 310_000,
            "sum_open_interest": np.full(len(met_ts), 80_000.0),
        }
    )

    panel = build_1m_feature_panel(flat_spot, flat_fut, flat_fund, flat_met)
    assert panel.height == n_mins
    assert (panel["leverage_star"] == 0).all()
    assert panel["sigma_safe"][-1] == pytest.approx(0.0)
    assert panel["ema_slope_15m"][-1] == pytest.approx(0.0)
    assert panel["signed_vol_imb_5m"][-1] == pytest.approx(0.0)
    assert panel["volume_shock_5m"][-1] == pytest.approx(0.0)
    assert panel["funding_rate_z30d"][-1] == pytest.approx(0.0)
    assert panel["rv_ratio_5m_60m"][-1] is None

    # No Polars NaN or +/-inf in any Float64 column
    for col, dtype in panel.schema.items():
        if dtype == pl.Float64:
            assert not bool(panel[col].is_infinite().any()), f"{col} contains +/-inf"
            assert not bool(panel[col].is_nan().any()), f"{col} contains Polars NaN instead of null"

    # Degenerate <= 0 price/EMA edge guard must return null, never inf/ZeroDivisionError
    zero_px_spot = flat_spot.with_columns(
        pl.lit(0.0).alias("open"),
        pl.lit(0.0).alias("high"),
        pl.lit(0.0).alias("low"),
        pl.lit(0.0).alias("close"),
    )
    zero_panel = build_1m_feature_panel(zero_px_spot, flat_fut, flat_fund, flat_met)
    assert zero_panel["ema_slope_15m"].null_count() == zero_panel.height
    assert zero_panel["perp_spot_basis_bps"].null_count() == zero_panel.height
    assert (zero_panel["leverage_star"] == 0).all()

    events = sample_cusum_events(panel)
    assert events.height == 0
    assert events.columns == [
        "decision_ts_ms",
        "side",
        "leverage_star",
        "ref_close",
        "sigma_short",
        "sigma_24h",
        "sigma_safe",
        *LOCKED_FEATURES,
    ]


def test_point_in_time_causality_is_invariant_to_future_perturbation():
    spot, fut, fund, met = _synthetic_market_tables(6000)
    feed_latency_ms = 500
    panel_orig = build_1m_feature_panel(spot, fut, fund, met, feed_latency_ms=feed_latency_ms)

    probe_idx = 5000
    probe_ts = int(panel_orig["decision_ts_ms"][probe_idx])

    # Mutate strictly future records across ALL 4 sources using their exact availability watermarks.
    # Notice bar probe_idx + 1 has ts_ms < probe_ts (by feed_latency_ms) but close_ts_ms + 1 + feed_latency_ms > probe_ts!
    spot_mut = spot.with_columns(
        pl.when((pl.col("close_ts_ms") + 1 + feed_latency_ms) > probe_ts)
        .then(pl.col("close") * 2.0)
        .otherwise(pl.col("close"))
        .alias("close"),
        pl.when((pl.col("close_ts_ms") + 1 + feed_latency_ms) > probe_ts)
        .then(pl.col("high") * 2.5)
        .otherwise(pl.col("high"))
        .alias("high"),
        pl.when((pl.col("close_ts_ms") + 1 + feed_latency_ms) > probe_ts)
        .then(pl.col("low") * 0.5)
        .otherwise(pl.col("low"))
        .alias("low"),
    )
    fut_mut = fut.with_columns(
        pl.when((pl.col("close_ts_ms") + 1 + feed_latency_ms) > probe_ts)
        .then(pl.col("close") * 1.5)
        .otherwise(pl.col("close"))
        .alias("close"),
        pl.when((pl.col("close_ts_ms") + 1 + feed_latency_ms) > probe_ts)
        .then(pl.col("volume") * 50.0)
        .otherwise(pl.col("volume"))
        .alias("volume"),
        pl.when((pl.col("close_ts_ms") + 1 + feed_latency_ms) > probe_ts)
        .then(pl.col("taker_buy_base_vol") * 80.0)
        .otherwise(pl.col("taker_buy_base_vol"))
        .alias("taker_buy_base_vol"),
    )
    fund_mut = fund.with_columns(
        pl.when((pl.col("ts_ms") + feed_latency_ms) > probe_ts)
        .then(pl.col("funding_rate") + 0.05)
        .otherwise(pl.col("funding_rate"))
        .alias("funding_rate")
    )
    met_mut = met.with_columns(
        pl.when(pl.col("available_ts_ms") > probe_ts)
        .then(pl.col("sum_open_interest") * 3.0)
        .otherwise(pl.col("sum_open_interest"))
        .alias("sum_open_interest")
    )

    panel_mut = build_1m_feature_panel(
        spot_mut, fut_mut, fund_mut, met_mut, feed_latency_ms=feed_latency_ms
    )

    prefix_orig = panel_orig.filter(pl.col("decision_ts_ms") <= probe_ts)
    prefix_mut = panel_mut.filter(pl.col("decision_ts_ms") <= probe_ts)
    assert prefix_orig.equals(prefix_mut)

    # Also verify truncating future rows leaves the entire prefix bit-for-bit identical
    panel_trunc = build_1m_feature_panel(
        spot.filter((pl.col("close_ts_ms") + 1 + feed_latency_ms) <= probe_ts),
        fut.filter((pl.col("close_ts_ms") + 1 + feed_latency_ms) <= probe_ts),
        fund.filter((pl.col("ts_ms") + feed_latency_ms) <= probe_ts),
        met.filter(pl.col("available_ts_ms") <= probe_ts),
        feed_latency_ms=feed_latency_ms,
    )
    assert prefix_orig.equals(panel_trunc)

    events_orig = sample_cusum_events(panel_orig).filter(pl.col("decision_ts_ms") <= probe_ts)
    events_mut = sample_cusum_events(panel_mut).filter(pl.col("decision_ts_ms") <= probe_ts)
    assert events_orig.equals(events_mut)

    events_atr_orig = sample_cusum_events(panel_orig, include_atr=True).filter(
        pl.col("decision_ts_ms") <= probe_ts
    )
    events_atr_mut = sample_cusum_events(panel_mut, include_atr=True).filter(
        pl.col("decision_ts_ms") <= probe_ts
    )
    assert events_atr_orig.equals(events_atr_mut)


def test_oi_locf_marks_null_past_30m_gap_and_zero_oi_guard():
    spot, fut, fund, met = _synthetic_market_tables(2200, flat_tail_start=2100)
    # Remove 90 minutes of metrics around bar 1900..1990
    gap_start = int(spot["ts_ms"][1900])
    gap_end = int(spot["ts_ms"][1990])
    met_gapped = met.filter((pl.col("ts_ms") < gap_start) | (pl.col("ts_ms") > gap_end))

    # Zero-OI guard: set one pre-gap OI row to 0.0 so shift(3) hits 0.0 at row 103
    zero_oi_ts = int(met_gapped["ts_ms"][100])
    zero_oi_target_avail = int(met_gapped["available_ts_ms"][103])
    met_gapped = met_gapped.with_columns(
        pl.when(pl.col("ts_ms") == zero_oi_ts)
        .then(0.0)
        .otherwise(pl.col("sum_open_interest"))
        .alias("sum_open_interest")
    )

    panel = build_1m_feature_panel(spot, fut, fund, met_gapped, oi_max_stale_ms=1_800_000)

    # Zero-OI lookback bar must yield null, never inf or NaN
    zero_oi_rows = panel.filter(
        (pl.col("decision_ts_ms") >= zero_oi_target_avail)
        & (pl.col("decision_ts_ms") < zero_oi_target_avail + 300_000)
    )
    assert zero_oi_rows.height > 0
    assert zero_oi_rows["oi_change_15m_pct"].null_count() == zero_oi_rows.height
    assert not bool(panel["oi_change_15m_pct"].is_infinite().any())
    assert not bool(panel["oi_change_15m_pct"].is_nan().any())

    # Last available before gap is ts = gap_start - 5m -> avail = gap_start + 10_000.
    # Inside <= 30m LOCF window: must stay populated (non-null).
    locf_rows = panel.filter(
        (pl.col("decision_ts_ms") >= gap_start + 10_000)
        & (pl.col("decision_ts_ms") <= gap_start + 10_000 + 1_800_000)
    )
    assert locf_rows.height > 0
    assert locf_rows["oi_change_15m_pct"].null_count() == 0

    # Strictly beyond 30m LOCF limit up to post-gap recovery: must be null (NaN in numpy)
    stale_rows = panel.filter(
        (pl.col("decision_ts_ms") > gap_start + 10_000 + 1_800_000)
        & (pl.col("decision_ts_ms") <= gap_end + 300_000)
    )
    assert stale_rows.height > 0
    assert stale_rows["oi_change_15m_pct"].null_count() == stale_rows.height
    assert bool(np.all(np.isnan(stale_rows["oi_change_15m_pct"].to_numpy())))

    # First 3 post-gap metrics points after a >30m gap must NOT bridge across the gap
    first_post_avail = gap_end + 5 * 60_000 + 310_000
    post_gap_bridge_rows = panel.filter(
        (pl.col("decision_ts_ms") >= first_post_avail)
        & (pl.col("decision_ts_ms") < first_post_avail + 900_000)
    )
    assert post_gap_bridge_rows.height > 0
    assert post_gap_bridge_rows["oi_change_15m_pct"].null_count() == post_gap_bridge_rows.height

    # Even a borderline 35m gap (>30m) must null both stale tail and all 3 post-gap bridge bars
    gap35_start = int(spot["ts_ms"][500])
    gap35_end = int(spot["ts_ms"][530])  # removes 500..530 -> step from 495m to 535m is 40m (>30m)
    met_35 = met.filter((pl.col("ts_ms") < gap35_start) | (pl.col("ts_ms") > gap35_end))
    panel_35 = build_1m_feature_panel(spot, fut, fund, met_35, oi_max_stale_ms=1_800_000)
    post35_avail = gap35_end + 5 * 60_000 + 310_000
    bridge_35 = panel_35.filter(
        (pl.col("decision_ts_ms") >= post35_avail)
        & (pl.col("decision_ts_ms") < post35_avail + 900_000)
    )
    assert bridge_35.height > 0
    assert bridge_35["oi_change_15m_pct"].null_count() == bridge_35.height
    recovered_35 = panel_35.filter(
        (pl.col("decision_ts_ms") >= post35_avail + 900_000)
        & (pl.col("decision_ts_ms") < post35_avail + 1_200_000)
    )
    assert recovered_35.height > 0
    assert recovered_35["oi_change_15m_pct"].null_count() == 0

    # Flat tail handles zero-vol cleanly
    assert panel["leverage_star"][2180] >= 0
    assert panel["volume_shock_5m"][2180] == pytest.approx(0.0)


def test_cusum_enforces_cooldown_horizon_scaling_and_locked_features():
    spot, fut, fund, met = _synthetic_market_tables(6000)
    panel = build_1m_feature_panel(spot, fut, fund, met)
    events = sample_cusum_events(panel, horizon_min=30, cusum_c=2.5, cooldown_min=30)

    assert events.height > 0
    assert events.columns == [
        "decision_ts_ms",
        "side",
        "leverage_star",
        "ref_close",
        "sigma_short",
        "sigma_24h",
        "sigma_safe",
        *LOCKED_FEATURES,
    ]
    assert set(events["side"].to_list()).issubset({-1, 1})

    for side_val in (1, -1):
        sub = events.filter(pl.col("side") == side_val)
        if sub.height > 1:
            diffs_min = sub["decision_ts_ms"].diff().drop_nulls() / 60_000.0
            assert bool((diffs_min >= 30.0).all())

    # Horizon scaling check: H=30 threshold is sqrt(30/5) = sqrt(6)x larger than H=5
    ev_5m = sample_cusum_events(panel, horizon_min=5, cusum_c=2.5, cooldown_min=0)
    ev_30m = sample_cusum_events(panel, horizon_min=30, cusum_c=2.5, cooldown_min=0)
    assert ev_5m.height > ev_30m.height > 0

    # Verify side-alignment math against raw panel columns
    joined = events.join(panel, on="decision_ts_ms", how="left", suffix="_raw")
    for raw_col, aligned_col in (
        ("ema_slope_15m", "ema_slope_15m_aligned"),
        ("signed_vol_imb_5m", "signed_vol_imb_5m_aligned"),
        ("perp_spot_basis_bps", "perp_spot_basis_bps_aligned"),
        ("funding_rate_z30d", "funding_rate_z30d_aligned"),
    ):
        expected = (joined[raw_col] * joined["side"].cast(pl.Float64)).to_numpy()
        actual = joined[aligned_col].to_numpy()
        np.testing.assert_allclose(actual, expected, equal_nan=True)

    # Deterministic per-side cooldown + cross-side independence test
    base_ms = 1_767_225_600_000
    n_syn = 45
    rets = np.zeros(n_syn, dtype=np.float64)
    rets[0] = 0.03   # +1 trigger at t=0m
    rets[5] = -0.03  # -1 trigger at t=5m (independent of +1 cooldown)
    rets[15] = 0.03  # +1 suppressed (15m < 30m)
    rets[30] = 0.03  # +1 allowed (30m >= 30m)
    syn_panel = pl.DataFrame(
        {
            "decision_ts_ms": base_ms + np.arange(n_syn, dtype=np.int64) * 60_000,
            "ref_close": np.full(n_syn, 90_000.0),
            "spot_ret_1m": rets,
            "sigma_1m_24h": np.full(n_syn, 0.001),
            "sigma_short": np.full(n_syn, 0.005),
            "sigma_24h": np.full(n_syn, 0.005),
            "sigma_safe": np.full(n_syn, 0.005),
            "leverage_star": np.full(n_syn, 66, dtype=np.int32),
            "rv_ratio_5m_60m": np.ones(n_syn),
            "atr_pct_rank_24h": np.full(n_syn, 0.5),
            "ema_slope_15m": np.full(n_syn, 0.002),
            "signed_vol_imb_5m": np.full(n_syn, 0.25),
            "volume_shock_5m": np.full(n_syn, 1.5),
            "perp_spot_basis_bps": np.full(n_syn, 3.0),
            "funding_rate_z30d": np.full(n_syn, 1.2),
            "oi_change_15m_pct": np.full(n_syn, 0.01),
        }
    )
    syn_events = sample_cusum_events(syn_panel, horizon_min=30, cusum_c=2.5, cooldown_min=30)
    assert syn_events["decision_ts_ms"].to_list() == [
        base_ms,
        base_ms + 5 * 60_000,
        base_ms + 30 * 60_000,
    ]
    assert syn_events["side"].to_list() == [1, -1, 1]
    assert syn_events["ema_slope_15m_aligned"].to_list() == pytest.approx([0.002, -0.002, 0.002])


def test_empty_auxiliary_tables_handled_cleanly():
    spot, _, _, _ = _synthetic_market_tables(200)
    empty_fut = pl.DataFrame(
        schema={
            "ts_ms": pl.Int64,
            "close_ts_ms": pl.Int64,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Float64,
            "taker_buy_base_vol": pl.Float64,
        }
    )
    empty_fund = pl.DataFrame(schema={"ts_ms": pl.Int64, "funding_rate": pl.Float64})
    empty_met = pl.DataFrame(
        schema={"ts_ms": pl.Int64, "available_ts_ms": pl.Int64, "sum_open_interest": pl.Float64}
    )

    panel = build_1m_feature_panel(spot, empty_fut, empty_fund, empty_met)
    assert panel.height == spot.height
    assert panel["perp_spot_basis_bps"].null_count() == panel.height
    assert panel["funding_rate_z30d"].null_count() == panel.height
    assert panel["oi_change_15m_pct"].null_count() == panel.height

    # Completely empty spot_1m as well -> empty panel & empty CUSUM events cleanly
    empty_spot = empty_fut.clone()
    empty_panel = build_1m_feature_panel(empty_spot, empty_fut, empty_fund, empty_met)
    assert empty_panel.height == 0
    assert empty_panel.columns == panel.columns
    empty_events = sample_cusum_events(empty_panel)
    assert empty_events.height == 0


def test_atr_15m_pct_metadata_export_and_opt_in_cusum_column():
    spot, fut, fund, met = _synthetic_market_tables(3000)
    feed_latency_ms = 500
    panel = build_1m_feature_panel(spot, fut, fund, met, feed_latency_ms=feed_latency_ms)
    assert "atr_15m_pct" in panel.columns
    assert panel.schema["atr_15m_pct"] == pl.Float64
    assert not bool(panel["atr_15m_pct"].is_nan().any())
    assert not bool(panel["atr_15m_pct"].is_infinite().any())
    assert panel["atr_15m_pct"][:14].null_count() == 14
    assert (panel["atr_15m_pct"][14:] > 0.0).all()

    # Degenerate <= 0 close or non-finite high/low must yield null, never NaN/inf
    bad_spot = spot.with_columns(
        pl.when(pl.int_range(pl.len()) == 100)
        .then(0.0)
        .otherwise(pl.col("close"))
        .alias("close"),
        pl.when(pl.int_range(pl.len()) == 200)
        .then(float("inf"))
        .when(pl.int_range(pl.len()) == 300)
        .then(float("nan"))
        .otherwise(pl.col("high"))
        .alias("high"),
        pl.when(pl.int_range(pl.len()) == 300)
        .then(float("nan"))
        .otherwise(pl.col("low"))
        .alias("low"),
    )
    bad_panel = build_1m_feature_panel(bad_spot, fut, fund, met, feed_latency_ms=feed_latency_ms)
    assert bad_panel["atr_15m_pct"][100] is None
    assert bad_panel["atr_15m_pct"][200] is None
    assert bad_panel["atr_15m_pct"][300] is None
    assert not bool(bad_panel["atr_15m_pct"].is_nan().any())
    assert not bool(bad_panel["atr_15m_pct"].is_infinite().any())

    expected_default_cols = [
        "decision_ts_ms",
        "side",
        "leverage_star",
        "ref_close",
        "sigma_short",
        "sigma_24h",
        "sigma_safe",
        *LOCKED_FEATURES,
    ]
    assert len(expected_default_cols) == 15

    ev_default = sample_cusum_events(panel, horizon_min=30, cusum_c=2.5, cooldown_min=30)
    ev_explicit_false = sample_cusum_events(
        panel, horizon_min=30, cusum_c=2.5, cooldown_min=30, include_atr=False
    )
    assert "atr_15m_pct" not in ev_default.columns
    assert ev_default.columns == expected_default_cols
    assert ev_explicit_false.equals(ev_default)

    ev_with_atr = sample_cusum_events(
        panel, horizon_min=30, cusum_c=2.5, cooldown_min=30, include_atr=True
    )
    assert "atr_15m_pct" in ev_with_atr.columns
    assert ev_with_atr.schema["atr_15m_pct"] == pl.Float64
    assert ev_with_atr.height == ev_default.height > 0
    assert ev_with_atr.drop("atr_15m_pct").equals(ev_default)
    assert (ev_with_atr["atr_15m_pct"].drop_nulls() > 0.0).all()

    joined = ev_with_atr.join(
        panel.select(["decision_ts_ms", pl.col("atr_15m_pct").alias("panel_atr")]),
        on="decision_ts_ms",
        how="left",
    )
    np.testing.assert_allclose(
        joined["atr_15m_pct"].to_numpy(),
        joined["panel_atr"].to_numpy(),
        equal_nan=True,
    )

    # Future perturbation invariance specifically verified for atr_15m_pct
    probe_idx = 2000
    probe_ts = int(panel["decision_ts_ms"][probe_idx])
    spot_future_mut = spot.with_columns(
        pl.when((pl.col("close_ts_ms") + 1 + feed_latency_ms) > probe_ts)
        .then(pl.col("high") * 3.0)
        .otherwise(pl.col("high"))
        .alias("high"),
        pl.when((pl.col("close_ts_ms") + 1 + feed_latency_ms) > probe_ts)
        .then(pl.col("low") * 0.3)
        .otherwise(pl.col("low"))
        .alias("low"),
        pl.when((pl.col("close_ts_ms") + 1 + feed_latency_ms) > probe_ts)
        .then(pl.col("close") * 1.8)
        .otherwise(pl.col("close"))
        .alias("close"),
    )
    panel_future_mut = build_1m_feature_panel(
        spot_future_mut, fut, fund, met, feed_latency_ms=feed_latency_ms
    )
    assert panel.filter(pl.col("decision_ts_ms") <= probe_ts)["atr_15m_pct"].equals(
        panel_future_mut.filter(pl.col("decision_ts_ms") <= probe_ts)["atr_15m_pct"]
    )
    ev_atr_mut = sample_cusum_events(
        panel_future_mut, horizon_min=30, cusum_c=2.5, cooldown_min=30, include_atr=True
    )
    assert ev_with_atr.filter(pl.col("decision_ts_ms") <= probe_ts).equals(
        ev_atr_mut.filter(pl.col("decision_ts_ms") <= probe_ts)
    )

    # Empty DataFrame handling for both include_atr=False and include_atr=True
    empty_panel = build_1m_feature_panel(spot.clear(), fut.clear(), fund.clear(), met.clear())
    assert empty_panel.height == 0
    assert "atr_15m_pct" in empty_panel.columns

    empty_ev_default = sample_cusum_events(empty_panel, include_atr=False)
    assert empty_ev_default.height == 0
    assert empty_ev_default.columns == expected_default_cols

    empty_ev_atr = sample_cusum_events(empty_panel, include_atr=True)
    assert empty_ev_atr.height == 0
    assert empty_ev_atr.columns == ev_with_atr.columns
    assert empty_ev_atr.schema == ev_with_atr.schema

    # Missing atr_15m_pct works with include_atr=False, rejects include_atr=True
    panel_no_atr = panel.drop("atr_15m_pct")
    assert sample_cusum_events(panel_no_atr, include_atr=False).equals(ev_default)
    with pytest.raises(ValueError, match="atr_15m_pct"):
        sample_cusum_events(panel_no_atr, include_atr=True)
    with pytest.raises(ValueError, match="atr_15m_pct"):
        sample_cusum_events(empty_panel.drop("atr_15m_pct"), include_atr=True)
