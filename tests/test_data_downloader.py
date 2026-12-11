import hashlib
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandera.errors
import polars as pl
import pyarrow.parquet as pq
import pytest

from moon_copilot.config import Gate1aConfig
from moon_copilot.data.downloader import (
    download_gate1a_data,
    parse_funding_csv_bytes,
    parse_futures_metrics_csv_bytes,
    parse_kline_1m_csv_bytes,
    parse_spot_1s_csv_bytes,
    stream_zip_to_parquet,
)
from moon_copilot.data.schemas import (
    normalize_timestamp_to_ms,
    validate_funding_df,
    validate_kline_1m_df,
    validate_metrics_df,
    validate_spot_1s_df,
)


def _make_zip_bytes(filename: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(filename, text)
    return buf.getvalue()


def test_mixed_ms_and_us_timestamps_normalize_to_ms():
    # 2024-12-31 23:59:59 in ms (13 digits) and 2025-01-01 00:00:00 in us (16 digits)
    df = pl.DataFrame({"raw_ts": [1735689599000, 1735689600000000]})
    out = df.select(normalize_timestamp_to_ms(pl.col("raw_ts")).alias("ts_ms"))
    assert out.schema["ts_ms"] == pl.Int64
    assert out["ts_ms"].to_list() == [1735689599000, 1735689600000]


def test_stream_spot_1s_zip_drops_extra_columns_writes_zstd_and_leaves_no_raw_files(
    tmp_path: Path,
):
    csv_text = (
        "1735689599000,90000.0,90010.0,89990.0,90005.0,1.5,1735689599999,135000.0,12,0.8,72000.0,0\n"
        "1735689600000000,90005.0,90020.0,90000.0,90015.0,2.0,1735689600999999,180000.0,15,1.1,99000.0,0\n"
    )
    zbytes = _make_zip_bytes("BTCUSDT-1s-2025-01.csv", csv_text)
    out_pq = tmp_path / "spot_1s" / "BTCUSDT" / "2025-01.parquet"

    rows = stream_zip_to_parquet(zbytes, parse_spot_1s_csv_bytes, out_pq)
    assert rows == 2
    assert out_pq.exists()

    # No .zip or .csv files should ever be written to disk
    leftover_raw = [p for p in tmp_path.rglob("*") if p.suffix in {".zip", ".csv"}]
    assert leftover_raw == []

    # Verify zstd compression and exact schema
    pf = pq.ParquetFile(out_pq)
    assert pf.metadata.row_group(0).column(0).compression == "ZSTD"

    loaded = pl.read_parquet(out_pq)
    assert loaded.columns == ["ts_ms", "open", "high", "low", "close"]
    assert loaded["ts_ms"].to_list() == [1735689599000, 1735689600000]
    validate_spot_1s_df(loaded)


def test_parsers_support_both_headerless_and_headered_csv_formats():
    # Spot 1s headered CSV
    spot_1s_hdr = (
        "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore\n"
        "1735689599000,90000.0,90010.0,89990.0,90005.0,1.5,1735689599999,135000.0,12,0.8,72000.0,0\n"
        "1735689600000000,90005.0,90020.0,90000.0,90015.0,2.0,1735689600999999,180000.0,15,1.1,99000.0,0\n"
    )
    df_1s = parse_spot_1s_csv_bytes(spot_1s_hdr.encode("utf-8"))
    assert df_1s.columns == ["ts_ms", "open", "high", "low", "close"]
    assert df_1s["ts_ms"].to_list() == [1735689599000, 1735689600000]

    # Kline 1m headerless (Binance Spot style) and headered (Binance Futures taker_buy_volume style)
    kline_nohdr = (
        "1735689540000,90000.0,90050.0,89950.0,90020.0,10.0,1735689599999,900000.0,100,6.0,540000.0,0\n"
        "1735689600000000,90020.0,90060.0,90000.0,90040.0,12.0,1735689659999999,1080000.0,120,7.0,630000.0,0\n"
    )
    df_1m_nohdr = parse_kline_1m_csv_bytes(kline_nohdr.encode("utf-8"))
    assert df_1m_nohdr.columns == [
        "ts_ms",
        "close_ts_ms",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "taker_buy_base_vol",
    ]
    assert df_1m_nohdr["ts_ms"].to_list() == [1735689540000, 1735689600000]
    assert df_1m_nohdr["close_ts_ms"].to_list() == [1735689599999, 1735689659999]

    kline_hdr = (
        "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore\n"
        + kline_nohdr
    )
    df_1m_hdr = parse_kline_1m_csv_bytes(kline_hdr.encode("utf-8"))
    assert df_1m_hdr.equals(df_1m_nohdr)

    # Funding rate headered and headerless
    fund_nohdr = "1735689600000,8,0.0001\n1735718400000,8,0.00015\n"
    fund_hdr = "calc_time,funding_interval_hours,last_funding_rate\n" + fund_nohdr
    df_fund_a = parse_funding_csv_bytes(fund_nohdr.encode("utf-8"))
    df_fund_b = parse_funding_csv_bytes(fund_hdr.encode("utf-8"))
    assert df_fund_a.equals(df_fund_b)
    assert df_fund_a.columns == ["ts_ms", "funding_rate"]
    validate_funding_df(df_fund_a)


def test_pandera_rejects_inverted_ohlc_and_non_monotonic_ts():
    # Non-monotonic ts_ms and high < low
    bad_df = pl.DataFrame(
        {
            "ts_ms": [2000, 1000],
            "open": [100.0, 100.0],
            "high": [99.0, 101.0],
            "low": [100.0, 99.0],
            "close": [100.0, 100.0],
        }
    )
    with pytest.raises(pandera.errors.SchemaError):
        validate_spot_1s_df(bad_df)

    # Duplicate ts_ms fails strict monotonic increase
    dup_ts = pl.DataFrame(
        {
            "ts_ms": [1000, 1000],
            "open": [100.0, 100.0],
            "high": [101.0, 101.0],
            "low": [99.0, 99.0],
            "close": [100.0, 100.0],
        }
    )
    with pytest.raises(pandera.errors.SchemaError):
        validate_spot_1s_df(dup_ts)

    # Inverted OHLC where high < open (even with high >= low)
    bad_ohlc_bounds = pl.DataFrame(
        {
            "ts_ms": [1000],
            "open": [105.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.0],
        }
    )
    with pytest.raises(pandera.errors.SchemaError):
        validate_spot_1s_df(bad_ohlc_bounds)

    # Non-positive price / infinite float rejected
    bad_kline = pl.DataFrame(
        {
            "ts_ms": [1000],
            "close_ts_ms": [60999],
            "open": [100.0],
            "high": [float("inf")],
            "low": [99.0],
            "close": [100.0],
            "volume": [10.0],
            "taker_buy_base_vol": [5.0],
        }
    )
    with pytest.raises(pandera.errors.SchemaError):
        validate_kline_1m_df(bad_kline)

    # Invalid metrics watermark (available_ts_ms <= ts_ms)
    bad_metrics = pl.DataFrame(
        {
            "ts_ms": [1000],
            "available_ts_ms": [1000],
            "sum_open_interest": [80000.0],
        }
    )
    with pytest.raises(pandera.errors.SchemaError):
        validate_metrics_df(bad_metrics)


def test_metrics_parser_applies_5m_plus_10s_availability_watermark():
    csv_text = (
        "create_time,symbol,sum_open_interest,sum_open_interest_value,"
        "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
        "count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
        "2026-01-01 00:00:00,BTCUSDT,80000.0,7200000000.0,1.2,1.1,1.3,0.95\n"
    )
    df = parse_futures_metrics_csv_bytes(csv_text.encode("utf-8"), ingest_margin_ms=10_000)
    validate_metrics_df(df)
    # 2026-01-01 00:00:00 = 1767225600000 ms; available at +5m (300_000) +10s (10_000)
    assert df["ts_ms"][0] == 1767225600000
    assert df["available_ts_ms"][0] == 1767225600000 + 310_000


def test_download_gate1a_data_mocked_respects_holdout_logs_404_and_verifies_checksum(
    tmp_path: Path,
):
    cfg = Gate1aConfig(
        symbol="BTCUSDT",
        horizon_min=30,
        target_g=2.0,
        leverage_k=3.0,
        min_leverage=5,
        max_leverage=100,
        fee_open=0.01,
        cusum_c=2.5,
        train_months=("2025-01",),
        holdout_months=("2025-02", "2025-03", "2025-04"),
        train_start_ms=int(datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000),
        holdout_start_ms=int(datetime(2025, 2, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000),
        holdout_end_ms=int(datetime(2025, 5, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000),
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
    )

    spot_1s_zip = _make_zip_bytes(
        "BTCUSDT-1s-2025-01.csv",
        "1735689600000000,90000.0,90010.0,89990.0,90005.0,1.5,1735689600999999,135000.0,12,0.8,72000.0,0\n",
    )
    spot_1m_zip = _make_zip_bytes(
        "BTCUSDT-1m-2025-01.csv",
        "1735689600000000,90000.0,90050.0,89950.0,90020.0,10.0,1735689659999999,900000.0,100,6.0,540000.0,0\n",
    )
    fut_1m_zip = _make_zip_bytes(
        "BTCUSDT-1m-2025-01.csv",
        "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore\n"
        "1735689600000,90010.0,90060.0,89960.0,90030.0,15.0,1735689659999,1350000.0,150,8.0,720000.0,0\n",
    )
    funding_zip = _make_zip_bytes(
        "BTCUSDT-fundingRate-2025-01.csv",
        "calc_time,funding_interval_hours,last_funding_rate\n1735689600000,8,0.0001\n",
    )
    metrics_day1_zip = _make_zip_bytes(
        "BTCUSDT-metrics-2025-01-01.csv",
        "create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,"
        "sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
        "2025-01-01 00:00:00,BTCUSDT,80000.0,7200000000.0,1.2,1.1,1.3,0.95\n",
    )

    payloads = {
        "/data/spot/monthly/klines/BTCUSDT/1s/BTCUSDT-1s-2025-01.zip": spot_1s_zip,
        "/data/spot/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2025-01.zip": spot_1m_zip,
        "/data/futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2025-01.zip": fut_1m_zip,
        "/data/futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2025-01.zip": funding_zip,
        "/data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-2025-01-01.zip": metrics_day1_zip,
    }
    requested_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        requested_paths.append(path)
        assert "2025-02" not in path and "2025-03" not in path and "2025-04" not in path
        if path.endswith(".CHECKSUM"):
            base = path[: -len(".CHECKSUM")]
            if base in payloads:
                digest = hashlib.sha256(payloads[base]).hexdigest()
                return httpx.Response(200, text=f"{digest}  archive.zip\n")
            return httpx.Response(404)
        if path in payloads:
            return httpx.Response(200, content=payloads[path])
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        manifest = download_gate1a_data(cfg, client=client)

    assert manifest["train_months"] == ["2025-01"]
    assert manifest["locked_holdout_months"] == ["2025-02", "2025-03", "2025-04"]
    assert manifest["datasets"]["spot_1s"]["2025-01"] == 1
    assert manifest["datasets"]["spot_1m"]["2025-01"] == 1
    assert manifest["datasets"]["futures_1m"]["2025-01"] == 1
    assert manifest["datasets"]["funding"]["2025-01"] == 1
    assert manifest["datasets"]["metrics"]["2025-01"] == 1
    assert len(manifest["missing_metrics_dates"]) == 30
    assert "2025-01-02" in manifest["missing_metrics_dates"]
    assert "2025-01-31" in manifest["missing_metrics_dates"]

    manifest_file = cfg.data_dir / "manifest.json"
    assert manifest_file.exists()
    assert json.loads(manifest_file.read_text(encoding="utf-8")) == manifest

    # Verify zero leftover .zip / .csv on disk
    leftover_raw = [p for p in cfg.data_dir.rglob("*") if p.suffix in {".zip", ".csv"}]
    assert leftover_raw == []

    # Verify checksum mismatch fails loudly
    bad_cfg = Gate1aConfig(
        symbol=cfg.symbol,
        horizon_min=cfg.horizon_min,
        target_g=cfg.target_g,
        leverage_k=cfg.leverage_k,
        min_leverage=cfg.min_leverage,
        max_leverage=cfg.max_leverage,
        fee_open=cfg.fee_open,
        cusum_c=cfg.cusum_c,
        train_months=cfg.train_months,
        holdout_months=cfg.holdout_months,
        train_start_ms=cfg.train_start_ms,
        holdout_start_ms=cfg.holdout_start_ms,
        holdout_end_ms=cfg.holdout_end_ms,
        data_dir=tmp_path / "data_bad_cs",
        reports_dir=tmp_path / "reports",
    )

    def bad_cs_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith(".CHECKSUM"):
            return httpx.Response(200, text="0" * 64 + "  archive.zip\n")
        if path in payloads:
            return httpx.Response(200, content=payloads[path])
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(bad_cs_handler)) as bad_client:
        with pytest.raises(ValueError, match="Checksum mismatch"):
            download_gate1a_data(bad_cfg, client=bad_client)

    # Verify cache-hit rerun makes zero network requests
    def fail_on_network(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("Expected cached Parquet reuse without HTTP requests")

    with httpx.Client(transport=httpx.MockTransport(fail_on_network)) as cached_client:
        manifest_cached = download_gate1a_data(cfg, client=cached_client)
    assert manifest_cached["datasets"] == manifest["datasets"]


def test_parsers_handle_integer_prefix_before_float_and_empty_header_only_csv():
    # 150 integer-formatted rows followed by float row must not fail Polars CSV type inference
    lines = [
        f"{1735689600000 + i * 60_000},90000,90010,89990,90005,0,{1735689600000 + i * 60_000 + 59_999},0,0,0,0,0"
        for i in range(150)
    ]
    lines.append(
        f"{1735689600000 + 150 * 60_000},90000.25,90010.5,89990.1,90005.75,1.25,{1735689600000 + 150 * 60_000 + 59_999},0,0,0.5,0,0"
    )
    df_1s = parse_spot_1s_csv_bytes("\n".join(lines).encode("utf-8"))
    assert df_1s.height == 151
    assert df_1s["close"][-1] == pytest.approx(90005.75)

    df_1m = parse_kline_1m_csv_bytes("\n".join(lines).encode("utf-8"))
    assert df_1m.height == 151
    assert df_1m["volume"][-1] == pytest.approx(1.25)

    # Empty header-only metrics CSV returns validated empty DataFrame
    hdr_only = (
        "create_time,symbol,sum_open_interest,sum_open_interest_value,"
        "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
        "count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
    )
    empty_metrics = parse_futures_metrics_csv_bytes(hdr_only.encode("utf-8"))
    assert empty_metrics.is_empty()
    assert empty_metrics.columns == ["ts_ms", "available_ts_ms", "sum_open_interest"]


def test_download_gate1a_rejects_holdout_timestamp_inside_train_archive(tmp_path: Path):
    cfg = Gate1aConfig(
        symbol="BTCUSDT",
        horizon_min=30,
        target_g=2.0,
        leverage_k=3.0,
        min_leverage=5,
        max_leverage=100,
        fee_open=0.01,
        cusum_c=2.5,
        train_months=("2025-01",),
        holdout_months=("2025-02", "2025-03", "2025-04"),
        train_start_ms=int(datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000),
        holdout_start_ms=int(datetime(2025, 2, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000),
        holdout_end_ms=int(datetime(2025, 5, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000),
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
    )
    # Timestamp right at holdout_start_ms (2025-02-01 00:00:00 UTC) smuggled into 2025-01 archive
    leaked_zip = _make_zip_bytes(
        "BTCUSDT-1s-2025-01.csv",
        f"{cfg.holdout_start_ms},90000.0,90010.0,89990.0,90005.0,1.0,{cfg.holdout_start_ms + 999},90000.0,1,0.5,45000.0,0\n",
    )

    def leak_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(".CHECKSUM"):
            return httpx.Response(404)
        return httpx.Response(200, content=leaked_zip)

    with httpx.Client(transport=httpx.MockTransport(leak_handler)) as client:
        with pytest.raises(ValueError, match="Holdout lock violated"):
            download_gate1a_data(cfg, client=client)
