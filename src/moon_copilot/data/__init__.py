"""Binance Vision data ingestion and validation modules."""

from moon_copilot.data.downloader import (
    BinanceVisionDownloader,
    download_gate1a_data,
    parse_funding_csv_bytes,
    parse_futures_metrics_csv_bytes,
    parse_kline_1m_csv_bytes,
    parse_spot_1s_csv_bytes,
    stream_zip_csv_to_parquet,
    stream_zip_to_parquet,
)
from moon_copilot.data.schemas import (
    FUNDING_SCHEMA,
    KLINE_1M_SCHEMA,
    METRICS_SCHEMA,
    SPOT_1S_SCHEMA,
    normalize_timestamp_to_ms,
    validate_funding_df,
    validate_kline_1m_df,
    validate_metrics_df,
    validate_spot_1s_df,
)

__all__ = [
    "BinanceVisionDownloader",
    "FUNDING_SCHEMA",
    "KLINE_1M_SCHEMA",
    "METRICS_SCHEMA",
    "SPOT_1S_SCHEMA",
    "download_gate1a_data",
    "normalize_timestamp_to_ms",
    "parse_funding_csv_bytes",
    "parse_futures_metrics_csv_bytes",
    "parse_kline_1m_csv_bytes",
    "parse_spot_1s_csv_bytes",
    "stream_zip_csv_to_parquet",
    "stream_zip_to_parquet",
    "validate_funding_df",
    "validate_kline_1m_df",
    "validate_metrics_df",
    "validate_spot_1s_df",
]
