from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from calendar import monthrange
from datetime import datetime, timezone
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
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_vol",
    "trades",
    "taker_buy_base_vol",
    "taker_buy_quote_vol",
    "ignore",
]
_FUNDING_COLS = ["calc_time", "funding_interval_hours", "last_funding_rate"]


def _prepare_csv_bytes(raw_bytes: bytes, first_token: str) -> tuple[bytes, bool, list[str]]:
    """Strip UTF-8 BOM and detect whether the CSV begins with the expected header token."""
    cleaned = raw_bytes.lstrip(b"\xef\xbb\xbf")
    lines = cleaned.splitlines()
    if not lines:
        return b"", False, []
    first_line = lines[0].decode("utf-8", errors="ignore").strip()
    has_header = first_line.lower().startswith(first_token.lower())
    headers = [part.strip() for part in first_line.split(",")] if has_header else []
    return cleaned, has_header, headers


def _read_kline_csv_subset(
    raw_bytes: bytes,
    header_cols: tuple[str, ...],
    headerless_indices: list[int],
    schema_overrides: dict[str, pl.DataType],
) -> pl.DataFrame:
    """Read either headered (Spot/Futures) or headerless Binance kline CSVs without unused columns."""
    cleaned, has_header, headers = _prepare_csv_bytes(raw_bytes, "open_time")
    if not cleaned.strip():
        return pl.DataFrame()

    if has_header:
        # Binance USD-M Futures CSV headers name column 9 `taker_buy_volume` instead of `taker_buy_base_vol`.
        col_map: dict[str, str] = {}
        selected_cols: list[str] = []
        overrides = dict(schema_overrides)
        for col in header_cols:
            if col in headers:
                selected_cols.append(col)
            elif col == "taker_buy_base_vol" and "taker_buy_volume" in headers:
                selected_cols.append("taker_buy_volume")
                col_map["taker_buy_volume"] = "taker_buy_base_vol"
                if "taker_buy_base_vol" in overrides:
                    overrides["taker_buy_volume"] = overrides.pop("taker_buy_base_vol")
            else:
                raise ValueError(f"Expected column {col!r} missing from kline header: {headers}")
        df = pl.read_csv(
            cleaned,
            has_header=True,
            columns=selected_cols,
            schema_overrides=overrides,
        )
        if col_map:
            df = df.rename(col_map)
        return df

    return pl.read_csv(
        cleaned,
        has_header=False,
        new_columns=_KLINE_COLS,
        columns=headerless_indices,
        schema_overrides=schema_overrides,
    )


def parse_spot_1s_csv_bytes(raw_bytes: bytes) -> pl.DataFrame:
    """Parse Spot 1s kline CSV bytes into normalized, deduplicated, validated OHLC rows."""
    df = _read_kline_csv_subset(
        raw_bytes,
        header_cols=("open_time", "open", "high", "low", "close"),
        headerless_indices=[0, 1, 2, 3, 4],
        schema_overrides={
            "open_time": pl.Int64,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
        },
    )
    if df.is_empty():
        empty = pl.DataFrame(
            schema={
                "ts_ms": pl.Int64,
                "open": pl.Float64,
                "high": pl.Float64,
                "low": pl.Float64,
                "close": pl.Float64,
            }
        )
        return validate_spot_1s_df(empty)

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
    """Parse Spot or Futures 1m kline CSV bytes into normalized, validated DataFrame."""
    df = _read_kline_csv_subset(
        raw_bytes,
        header_cols=(
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "taker_buy_base_vol",
        ),
        headerless_indices=[0, 1, 2, 3, 4, 5, 6, 9],
        schema_overrides={
            "open_time": pl.Int64,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Float64,
            "close_time": pl.Int64,
            "taker_buy_base_vol": pl.Float64,
        },
    )
    if df.is_empty():
        empty = pl.DataFrame(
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
        return validate_kline_1m_df(empty)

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
    """Parse Binance Futures fundingRate CSV bytes into validated [ts_ms, funding_rate]."""
    cleaned, has_header, _ = _prepare_csv_bytes(raw_bytes, "calc_time")
    if not cleaned.strip():
        return validate_funding_df(
            pl.DataFrame(schema={"ts_ms": pl.Int64, "funding_rate": pl.Float64})
        )

    df = pl.read_csv(
        cleaned,
        has_header=has_header,
        new_columns=_FUNDING_COLS if not has_header else None,
        columns=["calc_time", "last_funding_rate"] if has_header else [0, 2],
        schema_overrides={"calc_time": pl.Int64, "last_funding_rate": pl.Float64},
    )
    if df.is_empty():
        return validate_funding_df(
            pl.DataFrame(schema={"ts_ms": pl.Int64, "funding_rate": pl.Float64})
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


def parse_futures_metrics_csv_bytes(
    raw_bytes: bytes, ingest_margin_ms: int = 10_000
) -> pl.DataFrame:
    """Parse Futures 5m daily/metrics CSV bytes with strict +5m+ingest_margin_ms availability watermark."""
    cleaned, _, _ = _prepare_csv_bytes(raw_bytes, "create_time")
    if not cleaned.strip():
        return validate_metrics_df(
            pl.DataFrame(
                schema={
                    "ts_ms": pl.Int64,
                    "available_ts_ms": pl.Int64,
                    "sum_open_interest": pl.Float64,
                }
            )
        )

    df = pl.read_csv(
        cleaned,
        has_header=True,
        columns=["create_time", "sum_open_interest"],
        schema_overrides={"create_time": pl.String, "sum_open_interest": pl.Float64},
    )
    if df.is_empty():
        return validate_metrics_df(
            pl.DataFrame(
                schema={
                    "ts_ms": pl.Int64,
                    "available_ts_ms": pl.Int64,
                    "sum_open_interest": pl.Float64,
                }
            )
        )

    out = (
        df.with_columns(
            pl.col("create_time")
            .str.to_datetime(time_unit="ms", time_zone="UTC")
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


def _write_parquet_atomic(df: pl.DataFrame, out_path: Path) -> None:
    """Write zstd Parquet atomically without leaving temporary files behind."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".parquet.tmp")
    try:
        df.write_parquet(tmp_path, compression="zstd")
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _extract_single_csv_from_zip(zip_bytes: bytes, label: Path | str) -> bytes:
    """Read the first CSV payload inside an in-memory ZIP archive without touching disk."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError(f"No CSV found in archive for {label}")
        return zf.read(csv_names[0])


def stream_zip_to_parquet(
    zip_bytes: bytes,
    parser_fn: Callable[[bytes], pl.DataFrame],
    out_path: Path,
) -> int:
    """Extract CSV inside a ZIP in memory, validate/transform, write zstd Parquet, return row count."""
    raw_csv = _extract_single_csv_from_zip(zip_bytes, out_path)
    df = parser_fn(raw_csv)
    _write_parquet_atomic(df, out_path)
    return df.height


stream_zip_csv_to_parquet = stream_zip_to_parquet


def _verify_checksum_if_present(client: httpx.Client, url: str, payload: bytes) -> None:
    cs_resp = client.get(f"{url}.CHECKSUM")
    if cs_resp.status_code == 200:
        parts = cs_resp.text.strip().split()
        if not parts:
            return
        expected_hex = parts[0].lower()
        actual_hex = hashlib.sha256(payload).hexdigest().lower()
        if expected_hex != actual_hex:
            raise ValueError(
                f"Checksum mismatch for {url}: expected {expected_hex}, got {actual_hex}"
            )


def _assert_df_within_train_window(cfg: Gate1aConfig, df: pl.DataFrame) -> None:
    if df.height > 0:
        cfg.validate_holdout_lock(int(df["ts_ms"].max()))


class BinanceVisionDownloader:
    """Streaming Binance Vision archive downloader with holdout lock and Pandera validation."""

    def __init__(self, base_url: str = BASE_URL, timeout_s: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def download_gate1a(
        self, cfg: Gate1aConfig, client: httpx.Client | None = None
    ) -> dict:
        """Download months 1..9 only (strictly skipping holdout months) and write manifest."""
        overlap = set(cfg.train_months).intersection(cfg.holdout_months)
        if overlap:
            raise ValueError(
                f"Holdout lock violated: train_months overlaps holdout_months {sorted(overlap)}"
            )

        sym = cfg.symbol
        missing_metrics_dates: list[str] = []
        datasets: dict[str, dict[str, int]] = {}
        manifest: dict[str, object] = {
            "symbol": sym,
            "train_months": list(cfg.train_months),
            "locked_holdout_months": list(cfg.holdout_months),
            "missing_metrics_dates": missing_metrics_dates,
            "datasets": datasets,
        }

        owns_client = client is None
        http_client = (
            httpx.Client(timeout=self.timeout_s, follow_redirects=True)
            if client is None
            else client
        )
        try:
            for m in cfg.train_months:
                yr, mo = (int(x) for x in m.split("-"))
                month_start_ms = int(
                    datetime(yr, mo, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000
                )
                cfg.validate_holdout_lock(month_start_ms)

                jobs = [
                    (
                        "spot_1s",
                        f"{self.base_url}/spot/monthly/klines/{sym}/1s/{sym}-1s-{m}.zip",
                        parse_spot_1s_csv_bytes,
                    ),
                    (
                        "spot_1m",
                        f"{self.base_url}/spot/monthly/klines/{sym}/1m/{sym}-1m-{m}.zip",
                        parse_kline_1m_csv_bytes,
                    ),
                    (
                        "futures_1m",
                        f"{self.base_url}/futures/um/monthly/klines/{sym}/1m/{sym}-1m-{m}.zip",
                        parse_kline_1m_csv_bytes,
                    ),
                    (
                        "funding",
                        f"{self.base_url}/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{m}.zip",
                        parse_funding_csv_bytes,
                    ),
                ]
                for ds_name, url, parser in jobs:
                    out_pq = cfg.data_dir / ds_name / sym / f"{m}.parquet"
                    if not out_pq.exists():
                        resp = http_client.get(url)
                        resp.raise_for_status()
                        _verify_checksum_if_present(http_client, url, resp.content)
                        raw_csv = _extract_single_csv_from_zip(resp.content, out_pq)
                        df = parser(raw_csv)
                        _assert_df_within_train_window(cfg, df)
                        _write_parquet_atomic(df, out_pq)
                        rows = df.height
                    else:
                        max_ts = (
                            pl.scan_parquet(out_pq).select(pl.col("ts_ms").max()).collect().item()
                        )
                        if max_ts is not None:
                            cfg.validate_holdout_lock(int(max_ts))
                        rows = pl.scan_parquet(out_pq).select(pl.len()).collect().item()
                    datasets.setdefault(ds_name, {})[m] = rows

                _, days_in_month = monthrange(yr, mo)
                metrics_pq = cfg.data_dir / "metrics" / sym / f"{m}.parquet"
                if not metrics_pq.exists():
                    daily_frames: list[pl.DataFrame] = []
                    for d in range(1, days_in_month + 1):
                        date_str = f"{yr:04d}-{mo:02d}-{d:02d}"
                        url = f"{self.base_url}/futures/um/daily/metrics/{sym}/{sym}-metrics-{date_str}.zip"
                        resp = http_client.get(url)
                        if resp.status_code == 404:
                            missing_metrics_dates.append(date_str)
                            continue
                        resp.raise_for_status()
                        _verify_checksum_if_present(http_client, url, resp.content)
                        raw_csv = _extract_single_csv_from_zip(resp.content, date_str)
                        daily_frames.append(
                            parse_futures_metrics_csv_bytes(raw_csv, cfg.oi_ingest_margin_ms)
                        )
                    if daily_frames:
                        m_df = validate_metrics_df(
                            pl.concat(daily_frames)
                            .unique(subset=["ts_ms"], keep="last")
                            .sort("ts_ms")
                        )
                        _assert_df_within_train_window(cfg, m_df)
                        _write_parquet_atomic(m_df, metrics_pq)
                        datasets.setdefault("metrics", {})[m] = m_df.height
                else:
                    max_ts = (
                        pl.scan_parquet(metrics_pq).select(pl.col("ts_ms").max()).collect().item()
                    )
                    if max_ts is not None:
                        cfg.validate_holdout_lock(int(max_ts))
                    rows = pl.scan_parquet(metrics_pq).select(pl.len()).collect().item()
                    datasets.setdefault("metrics", {})[m] = rows
        finally:
            if owns_client:
                http_client.close()

        manifest_path = cfg.data_dir / "manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest


def download_gate1a_data(
    cfg: Gate1aConfig,
    timeout_s: float = 120.0,
    client: httpx.Client | None = None,
) -> dict:
    """Download months 1..9 only (strictly skipping holdout months) and write manifest."""
    return BinanceVisionDownloader(timeout_s=timeout_s).download_gate1a(cfg, client=client)
