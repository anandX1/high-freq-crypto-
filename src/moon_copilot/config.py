from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

LOCKED_FEATURES: tuple[str, ...] = (
    "rv_ratio_5m_60m",
    "atr_pct_rank_24h",
    "ema_slope_15m_aligned",
    "signed_vol_imb_5m_aligned",
    "volume_shock_5m",
    "perp_spot_basis_bps_aligned",
    "funding_rate_z30d_aligned",
    "oi_change_15m_pct",
)


def _add_months(year: int, month: int, delta: int) -> tuple[int, int]:
    total = year * 12 + (month - 1) + delta
    return total // 12, (total % 12) + 1


def _month_start_ms(year: int, month: int) -> int:
    return int(datetime(year, month, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)


@dataclass(frozen=True)
class Gate1aConfig:
    """Locked configuration for the Gate 1a BTCUSDT 30m +200% pilot."""

    symbol: str
    horizon_min: int
    target_g: float
    leverage_k: float
    min_leverage: int
    max_leverage: int
    fee_open: float
    cusum_c: float
    train_months: tuple[str, ...]
    holdout_months: tuple[str, ...]
    train_start_ms: int
    holdout_start_ms: int
    holdout_end_ms: int
    data_dir: Path
    reports_dir: Path
    feed_latency_ms: int = 500
    oi_ingest_margin_ms: int = 10_000
    oi_max_stale_ms: int = 1_800_000

    @property
    def train_end_ms(self) -> int:
        """Inclusive last UTC millisecond before the locked 3-month holdout starts."""
        return self.holdout_start_ms - 1

    @classmethod
    def default_12m_window(
        cls,
        end_month: str = "2026-11",
        data_dir: Path = Path("data"),
        reports_dir: Path = Path("reports"),
    ) -> "Gate1aConfig":
        """Build the locked 9-month train / 3-month holdout Gate 1a configuration."""
        parts = end_month.split("-")
        if len(parts) != 2:
            raise ValueError(f"end_month must be YYYY-MM, got {end_month!r}")
        end_y, end_m = int(parts[0]), int(parts[1])
        if not 1 <= end_m <= 12:
            raise ValueError(f"Month out of range in end_month={end_month!r}")

        months: list[str] = []
        for offset in range(-11, 1):
            y, m = _add_months(end_y, end_m, offset)
            months.append(f"{y:04d}-{m:02d}")
        train_months = tuple(months[:9])
        holdout_months = tuple(months[9:])

        ty, tm = (int(x) for x in train_months[0].split("-"))
        hy, hm = (int(x) for x in holdout_months[0].split("-"))
        ey, em = _add_months(end_y, end_m, 1)

        return cls(
            symbol="BTCUSDT",
            horizon_min=30,
            target_g=2.0,
            leverage_k=3.0,
            min_leverage=5,
            max_leverage=100,
            fee_open=0.01,
            cusum_c=2.5,
            train_months=train_months,
            holdout_months=holdout_months,
            train_start_ms=_month_start_ms(ty, tm),
            holdout_start_ms=_month_start_ms(hy, hm),
            holdout_end_ms=_month_start_ms(ey, em),
            data_dir=data_dir,
            reports_dir=reports_dir,
        )

    def validate_holdout_lock(self, max_ts_ms: int) -> None:
        """Raise ValueError if any timestamp reaches the locked final 3-month holdout."""
        if max_ts_ms >= self.holdout_start_ms:
            raise ValueError(
                f"Holdout lock violated: timestamp {max_ts_ms} >= holdout_start_ms {self.holdout_start_ms}"
            )
