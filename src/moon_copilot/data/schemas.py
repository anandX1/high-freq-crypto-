from __future__ import annotations

import pandera.polars as pa
import polars as pl


def normalize_timestamp_to_ms(raw_ts: pl.Expr) -> pl.Expr:
    """Convert mixed Binance Spot millisecond (13-digit) and post-2025 microsecond (16-digit) timestamps to ms."""
    ts_i64 = raw_ts.cast(pl.Int64)
    return pl.when(ts_i64 > 100_000_000_000_000).then(ts_i64 // 1000).otherwise(ts_i64)


def _finite_float_checks(*extra: pa.Check) -> list[pa.Check]:
    """Require finite (non-NaN, non-Inf) values alongside any domain checks."""
    return [
        pa.Check(
            lambda data: data.lazyframe.select(pl.col(data.key).is_finite()),
            name="finite_float",
        ),
        *extra,
    ]


def _monotonic_ts_check(data: pa.PolarsData) -> pl.LazyFrame:
    """Verify ts_ms is strictly increasing across rows."""
    return data.lazyframe.select(
        pl.when(pl.int_range(pl.len()) == 0)
        .then(pl.col("ts_ms").is_not_null())
        .otherwise(pl.col("ts_ms").diff() > 0)
    )


def _ohlc_bounds_check(data: pa.PolarsData) -> pl.LazyFrame:
    """Verify high >= max(open, close, low) and low <= min(open, close, high)."""
    return data.lazyframe.select(
        (pl.col("high") >= pl.col("low"))
        & (pl.col("high") >= pl.col("open"))
        & (pl.col("high") >= pl.col("close"))
        & (pl.col("low") <= pl.col("open"))
        & (pl.col("low") <= pl.col("close"))
    )


SPOT_1S_SCHEMA = pa.DataFrameSchema(
    {
        "ts_ms": pa.Column(pl.Int64, nullable=False),
        "open": pa.Column(pl.Float64, _finite_float_checks(pa.Check.gt(0.0)), nullable=False),
        "high": pa.Column(pl.Float64, _finite_float_checks(pa.Check.gt(0.0)), nullable=False),
        "low": pa.Column(pl.Float64, _finite_float_checks(pa.Check.gt(0.0)), nullable=False),
        "close": pa.Column(pl.Float64, _finite_float_checks(pa.Check.gt(0.0)), nullable=False),
    },
    checks=[
        pa.Check(_monotonic_ts_check, name="monotonic_ts_ms"),
        pa.Check(_ohlc_bounds_check, name="ohlc_bounds"),
    ],
    strict=True,
)

KLINE_1M_SCHEMA = pa.DataFrameSchema(
    {
        "ts_ms": pa.Column(pl.Int64, nullable=False),
        "close_ts_ms": pa.Column(pl.Int64, nullable=False),
        "open": pa.Column(pl.Float64, _finite_float_checks(pa.Check.gt(0.0)), nullable=False),
        "high": pa.Column(pl.Float64, _finite_float_checks(pa.Check.gt(0.0)), nullable=False),
        "low": pa.Column(pl.Float64, _finite_float_checks(pa.Check.gt(0.0)), nullable=False),
        "close": pa.Column(pl.Float64, _finite_float_checks(pa.Check.gt(0.0)), nullable=False),
        "volume": pa.Column(pl.Float64, _finite_float_checks(pa.Check.ge(0.0)), nullable=False),
        "taker_buy_base_vol": pa.Column(
            pl.Float64, _finite_float_checks(pa.Check.ge(0.0)), nullable=False
        ),
    },
    checks=[
        pa.Check(_monotonic_ts_check, name="monotonic_ts_ms"),
        pa.Check(_ohlc_bounds_check, name="ohlc_bounds"),
        pa.Check(
            lambda data: data.lazyframe.select(pl.col("close_ts_ms") >= pl.col("ts_ms")),
            name="close_ge_open_ts",
        ),
    ],
    strict=True,
)

FUNDING_SCHEMA = pa.DataFrameSchema(
    {
        "ts_ms": pa.Column(pl.Int64, nullable=False),
        "funding_rate": pa.Column(pl.Float64, _finite_float_checks(), nullable=False),
    },
    checks=[pa.Check(_monotonic_ts_check, name="monotonic_ts_ms")],
    strict=True,
)

METRICS_SCHEMA = pa.DataFrameSchema(
    {
        "ts_ms": pa.Column(pl.Int64, nullable=False),
        "available_ts_ms": pa.Column(pl.Int64, nullable=False),
        "sum_open_interest": pa.Column(
            pl.Float64, _finite_float_checks(pa.Check.ge(0.0)), nullable=False
        ),
    },
    checks=[
        pa.Check(_monotonic_ts_check, name="monotonic_ts_ms"),
        pa.Check(
            lambda data: data.lazyframe.select(pl.col("available_ts_ms") > pl.col("ts_ms")),
            name="watermark_gt_ts",
        ),
    ],
    strict=True,
)


def validate_spot_1s_df(df: pl.DataFrame) -> pl.DataFrame:
    """Validate normalized Spot 1s OHLC DataFrame against Pandera schema."""
    return SPOT_1S_SCHEMA.validate(df)


def validate_kline_1m_df(df: pl.DataFrame) -> pl.DataFrame:
    """Validate normalized Spot/Futures 1m kline DataFrame against Pandera schema."""
    return KLINE_1M_SCHEMA.validate(df)


def validate_funding_df(df: pl.DataFrame) -> pl.DataFrame:
    """Validate normalized Futures fundingRate DataFrame against Pandera schema."""
    return FUNDING_SCHEMA.validate(df)


def validate_metrics_df(df: pl.DataFrame) -> pl.DataFrame:
    """Validate watermarked Futures daily/metrics DataFrame against Pandera schema."""
    return METRICS_SCHEMA.validate(df)
