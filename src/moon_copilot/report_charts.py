from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from moon_copilot.config import Gate1aConfig
from moon_copilot.features.cusum import compute_mean_spacing_min, sample_cusum_events
from moon_copilot.features.pit_features import build_1m_feature_panel
from moon_copilot.run_gate1a import (
    _compute_basis_stress_p95,
    _load_concat_parquet,
    _sample_lognormal_delays_ms,
)
from moon_copilot.sim.contract_sim import (
    OUTCOME_BUST,
    OUTCOME_TARGET,
    OUTCOME_TIMEOUT,
    ContractParams,
    simulate_events_1s,
)
from moon_copilot.sim.futures_sim import (
    OUTCOME_SL,
    OUTCOME_TP,
    FuturesContractParams,
    simulate_futures_events_1s,
)

_MOON_OUTCOME_LABELS = {OUTCOME_BUST: "BUST", OUTCOME_TIMEOUT: "TIMEOUT", OUTCOME_TARGET: "TARGET"}
_FUT_OUTCOME_LABELS = {-1: "NO_TRADE_SUBFEE", OUTCOME_SL: "SL", OUTCOME_TIMEOUT: "TIMEOUT", OUTCOME_TP: "TP"}


def _bootstrap_distribution(
    pnls: np.ndarray, expected_block_len: float = 10.0, n_boot: int = 2000, seed: int = 42
) -> np.ndarray:
    clean = pnls[np.isfinite(pnls)]
    n = len(clean)
    if n == 0:
        return np.zeros(1, dtype=np.float64)
    p_stop = min(1.0, 1.0 / max(1.0, expected_block_len))
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.empty(n, dtype=np.int64)
        pos = int(rng.integers(0, n))
        for k in range(n):
            idx[k] = pos
            pos = int(rng.integers(0, n)) if rng.random() < p_stop else (pos + 1) % n
        means[b] = float(np.mean(clean[idx]))
    return means


def _outcome_shares(outcomes: np.ndarray) -> tuple[float, float, float]:
    valid = outcomes[outcomes >= 0]
    if len(valid) == 0:
        return 0.0, 0.0, 0.0
    tot = float(len(valid))
    return (
        100.0 * float(np.sum(valid == 0)) / tot,
        100.0 * float(np.sum(valid == 1)) / tot,
        100.0 * float(np.sum(valid == 2)) / tot,
    )


def _fmt_utc(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def generate_simulation_showcase(
    cfg: Gate1aConfig, sample_limit: int = 100
) -> dict:
    """Run real cached-data simulations across Moon.com & Perpetual Futures and render charts/CSV/report."""
    overlap = set(cfg.train_months).intersection(cfg.holdout_months)
    if overlap:
        raise ValueError(f"Holdout lock violated: {sorted(overlap)}")
    cfg.validate_holdout_lock(cfg.train_end_ms)

    spot_1m = _load_concat_parquet(cfg, "spot_1m")
    fut_1m = _load_concat_parquet(cfg, "futures_1m")
    spot_1s = _load_concat_parquet(cfg, "spot_1s")
    funding = _load_concat_parquet(cfg, "funding")
    metrics = _load_concat_parquet(cfg, "metrics")

    basis_stress_p95 = _compute_basis_stress_p95(spot_1m, fut_1m)
    panel = build_1m_feature_panel(
        spot_1m, fut_1m, funding, metrics,
        horizon_min=cfg.horizon_min,
        leverage_k=cfg.leverage_k,
        min_leverage=cfg.min_leverage,
        max_leverage=cfg.max_leverage,
        feed_latency_ms=cfg.feed_latency_ms,
        oi_max_stale_ms=cfg.oi_max_stale_ms,
    )
    events = sample_cusum_events(
        panel, horizon_min=cfg.horizon_min, cusum_c=cfg.cusum_c, cooldown_min=cfg.horizon_min, include_atr=True
    )
    events = events.filter(pl.col("leverage_star") > 0)

    ts_1s = spot_1s["ts_ms"].to_numpy()
    hi_1s = spot_1s["high"].to_numpy()
    lo_1s = spot_1s["low"].to_numpy()
    cl_1s = spot_1s["close"].to_numpy()
    fund_ts = funding["ts_ms"].to_numpy()
    fund_rates = funding["funding_rate"].to_numpy()

    dec_ts = events["decision_ts_ms"].to_numpy()
    sides = events["side"].to_numpy()
    moon_levs = events["leverage_star"].to_numpy()
    ref_closes = events["ref_close"].to_numpy()
    atrs = events["atr_15m_pct"].to_numpy()
    n_ev = len(dec_ts)
    mean_spacing_min = compute_mean_spacing_min(events)

    # 1) Moon.com Manual Close baseline (Var A, f_perf=10%, p50=2.5s / p95=6.0s)
    d_ent_moon = _sample_lognormal_delays_ms(n_ev, 2.5, 6.0, seed=11)
    d_ext_moon = _sample_lognormal_delays_ms(n_ev, 2.5, 6.0, seed=22)
    miss_moon = np.random.default_rng(77).random(n_ev) < 0.05
    moon_params = ContractParams(
        target_g=2.0, horizon_sec=cfg.horizon_min * 60,
        fee_open=0.01, fee_perf=0.10, fee_inside=False,
        d_entry=0.0002, d_exit=0.0002, manual_close=True, p_miss=0.05, basis_stress=basis_stress_p95,
    )
    moon_out, moon_pnl, _ = simulate_events_1s(
        ts_1s, hi_1s, lo_1s, cl_1s, dec_ts, sides, moon_levs, d_ent_moon, d_ext_moon, miss_moon, moon_params
    )

    # 2) Futures Config A (2:1 ATR, Taker 14 bps, 1s API delay)
    delay_api = np.full(n_ev, 1000, dtype=np.int64)
    fut_a_params = FuturesContractParams(
        k_tp=2.0, k_sl=1.0, horizon_sec=cfg.horizon_min * 60,
        cost_entry=0.0007, cost_exit_tp=0.0007, cost_exit_sl=0.0007, cost_exit_timeout=0.0007,
    )
    fut_a_out, fut_a_pnl, _, fut_a_lev = simulate_futures_events_1s(
        ts_1s, hi_1s, lo_1s, cl_1s, fund_ts, fund_rates, dec_ts, sides, atrs, delay_api, fut_a_params
    )

    # 3) Futures Config B (1:1 ATR, Taker 14 bps, 1s API delay)
    fut_b_taker_params = FuturesContractParams(
        k_tp=1.5, k_sl=1.5, horizon_sec=cfg.horizon_min * 60,
        cost_entry=0.0007, cost_exit_tp=0.0007, cost_exit_sl=0.0007, cost_exit_timeout=0.0007,
    )
    fut_bt_out, fut_bt_pnl, _, fut_bt_lev = simulate_futures_events_1s(
        ts_1s, hi_1s, lo_1s, cl_1s, fund_ts, fund_rates, dec_ts, sides, atrs, delay_api, fut_b_taker_params
    )

    # 4) Futures Config B (1:1 ATR, Maker 8 bps, 1s API delay)
    fut_b_maker_params = FuturesContractParams(
        k_tp=1.5, k_sl=1.5, horizon_sec=cfg.horizon_min * 60,
        cost_entry=0.0002, cost_exit_tp=0.0002, cost_exit_sl=0.0006, cost_exit_timeout=0.0006,
    )
    fut_bm_out, fut_bm_pnl, _, fut_bm_lev = simulate_futures_events_1s(
        ts_1s, hi_1s, lo_1s, cl_1s, fund_ts, fund_rates, dec_ts, sides, atrs, delay_api, fut_b_maker_params
    )

    # Prepare cumulative additive PnL curves (active trades only; skipped = 0 PnL contribution)
    moon_cum = np.cumsum(np.where(np.isfinite(moon_pnl), moon_pnl, 0.0)) * 100.0
    fut_a_cum = np.cumsum(np.where(np.isfinite(fut_a_pnl), fut_a_pnl, 0.0)) * 100.0
    fut_bt_cum = np.cumsum(np.where(np.isfinite(fut_bt_pnl), fut_bt_pnl, 0.0)) * 100.0
    fut_bm_cum = np.cumsum(np.where(np.isfinite(fut_bm_pnl), fut_bm_pnl, 0.0)) * 100.0

    # Render 2x2 publication figure
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    png_path = cfg.reports_dir / "simulation_results.png"

    plt.style.use("seaborn-v0_8-darkgrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    fig.suptitle(
        f"BTCUSDT Empirical Simulation ({cfg.train_months[0]} to {cfg.train_months[-1]}, {n_ev:,} CUSUM Events, 30m Hold)",
        fontsize=14,
        fontweight="bold",
    )

    # Panel 1: Cumulative Unfiltered Return (%) - Futures Zoom + Moon.com callout
    ax1 = axes[0, 0]
    x_ev = np.arange(n_ev)
    ax1.plot(x_ev, fut_a_cum, label="Futures 2:1 ATR (Taker 14 bps, 0.5% risk)", color="#ff7f0e", linewidth=1.8)
    ax1.plot(x_ev, fut_bt_cum, label="Futures 1:1 ATR (Taker 14 bps, 0.5% risk)", color="#1f77b4", linewidth=1.8)
    ax1.plot(x_ev, fut_bm_cum, label="Futures 1:1 ATR (Maker 8 bps, 0.5% risk)", color="#2ca02c", linewidth=2.0)
    ax1.axhline(0.0, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
    ax1.set_title("Cumulative Unfiltered Futures Equity Return (%)")
    ax1.set_xlabel("CUSUM Event Index (8,448 Triggers)")
    ax1.set_ylabel("Cumulative Futures Return (%)")
    ax1.text(
        0.03,
        0.06,
        f"Moon.com Barrier (same {n_ev:,} events):\n{moon_cum[-1]:,.0f}% cumulative ({float(np.nanmean(moon_pnl))*100.0:.2f}% / trade)",
        transform=ax1.transAxes,
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#fde8e8", "edgecolor": "#d62728", "alpha": 0.92},
    )
    ax1.legend(fontsize=8, loc="lower right")

    # Panel 2: Outcome Shares (%)
    ax2 = axes[0, 1]
    labels = ["Moon.com\nBarrier", "Futures 2:1\nTaker 14bps", "Futures 1:1\nTaker 14bps", "Futures 1:1\nMaker 8bps"]
    shares = np.array([
        _outcome_shares(moon_out),
        _outcome_shares(fut_a_out),
        _outcome_shares(fut_bt_out),
        _outcome_shares(fut_bm_out),
    ])
    x_pos = np.arange(len(labels))
    ax2.bar(x_pos, shares[:, 0], label="Bust / SL (%)", color="#d62728", alpha=0.88)
    ax2.bar(x_pos, shares[:, 1], bottom=shares[:, 0], label="Timeout (%)", color="#7f7f7f", alpha=0.75)
    ax2.bar(x_pos, shares[:, 2], bottom=shares[:, 0] + shares[:, 1], label="Target / TP (%)", color="#2ca02c", alpha=0.88)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylim(0, 122)
    ax2.set_title("Active Trade Outcome Breakdown")
    ax2.set_ylabel("Share of Active Trades (%)")
    ax2.legend(fontsize=8, ncol=3, loc="upper center")

    # Panel 3: Stationary Bootstrap Mean EV Distribution + Futures Zoom Inset
    ax3 = axes[1, 0]
    boot_moon = _bootstrap_distribution(moon_pnl, n_boot=1000, seed=1) * 100.0
    boot_bt = _bootstrap_distribution(fut_bt_pnl, n_boot=1000, seed=2) * 100.0
    boot_bm = _bootstrap_distribution(fut_bm_pnl, n_boot=1000, seed=3) * 100.0
    ax3.hist(boot_moon, bins=25, alpha=0.70, color="#d62728", label=f"Moon.com (p05={np.percentile(boot_moon, 5):.2f}%)")
    ax3.hist(boot_bt, bins=18, alpha=0.75, color="#1f77b4", label=f"Futures 14bps (p05={np.percentile(boot_bt, 5):.3f}%)")
    ax3.hist(boot_bm, bins=18, alpha=0.75, color="#2ca02c", label=f"Futures 8bps (p05={np.percentile(boot_bm, 5):.3f}%)")
    ax3.axvline(0.0, color="black", linestyle="--", linewidth=1.0, label="Breakeven (0%)")
    ax3.set_title("Stationary Block Bootstrap Mean EV (% per Trade)")
    ax3.set_xlabel("Mean PnL per Trade (%)")
    ax3.set_ylabel("Bootstrap Frequency")
    ax3.legend(fontsize=7.5, loc="upper left")
    inset = ax3.inset_axes([0.38, 0.25, 0.56, 0.52])
    inset.hist(boot_bt, bins=22, alpha=0.72, color="#1f77b4")
    inset.hist(boot_bm, bins=22, alpha=0.72, color="#2ca02c")
    inset.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
    inset.set_title("Futures Zoom (-0.45% to +0.05%)", fontsize=8)
    inset.set_xlim(min(-0.45, float(np.min(boot_bt)) * 1.1), 0.05)
    inset.tick_params(labelsize=7)

    # Panel 4: Active Trade Retention vs Mean Friction
    ax4 = axes[1, 1]
    active_counts = [
        int(np.sum(moon_out >= 0)),
        int(np.sum(fut_a_out >= 0)),
        int(np.sum(fut_bt_out >= 0)),
        int(np.sum(fut_bm_out >= 0)),
    ]
    mean_bps_drag = [
        float(np.nanmean(moon_pnl)) * 100.0 if active_counts[0] else 0.0,
        float(np.nanmean(fut_a_pnl)) * 100.0 if active_counts[1] else 0.0,
        float(np.nanmean(fut_bt_pnl)) * 100.0 if active_counts[2] else 0.0,
        float(np.nanmean(fut_bm_pnl)) * 100.0 if active_counts[3] else 0.0,
    ]
    bars = ax4.bar(x_pos, active_counts, color=["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"], alpha=0.85)
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(labels, fontsize=9)
    ax4.set_title("Active Trades Passing Fee Floor vs. Mean EV (%)")
    ax4.set_ylabel("Active Trade Count (out of total triggers)")
    for idx_b, bar in enumerate(bars):
        ax4.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(1.0, max(active_counts) * 0.02),
            f"{active_counts[idx_b]:,}\n({mean_bps_drag[idx_b]:+.2f}%)",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax4.set_ylim(0, max(10, int(max(active_counts) * 1.18)))

    fig.savefig(png_path, dpi=180)
    plt.close(fig)

    # Export sample real trades CSV (prefer events where Futures Maker 8 bps was active)
    active_bm_idx = np.flatnonzero(fut_bm_out >= 0)
    pick_idx = active_bm_idx[:sample_limit] if len(active_bm_idx) > 0 else np.arange(min(sample_limit, n_ev))

    sample_df = pl.DataFrame(
        {
            "event_index": pick_idx.tolist(),
            "decision_ts_utc": [_fmt_utc(int(dec_ts[i])) for i in pick_idx],
            "side": ["LONG" if int(sides[i]) == 1 else "SHORT" for i in pick_idx],
            "ref_close_usdt": [round(float(ref_closes[i]), 2) for i in pick_idx],
            "atr_15m_bps": [round(float(atrs[i]) * 10_000.0, 2) if np.isfinite(atrs[i]) else None for i in pick_idx],
            "moon_lev_star": [int(moon_levs[i]) for i in pick_idx],
            "moon_outcome": [_MOON_OUTCOME_LABELS.get(int(moon_out[i]), "SKIP") for i in pick_idx],
            "moon_net_pnl": [round(float(moon_pnl[i]), 5) if np.isfinite(moon_pnl[i]) else None for i in pick_idx],
            "fut_maker_8bps_lev": [round(float(fut_bm_lev[i]), 2) for i in pick_idx],
            "fut_maker_8bps_outcome": [_FUT_OUTCOME_LABELS.get(int(fut_bm_out[i]), "SKIP") for i in pick_idx],
            "fut_maker_8bps_eq_pnl": [round(float(fut_bm_pnl[i]), 5) if np.isfinite(fut_bm_pnl[i]) else None for i in pick_idx],
            "fut_taker_14bps_outcome": [_FUT_OUTCOME_LABELS.get(int(fut_bt_out[i]), "SKIP") for i in pick_idx],
            "fut_taker_14bps_eq_pnl": [round(float(fut_bt_pnl[i]), 5) if np.isfinite(fut_bt_pnl[i]) else None for i in pick_idx],
        }
    )
    csv_path = cfg.reports_dir / "simulation_trades_sample.csv"
    sample_df.write_csv(csv_path)

    # Render Markdown simulation showcase report
    rows_summary = [
        ("Moon.com Barrier (`Manual, 1% + 10% fees, p95=6s`)", active_counts[0], *shares[0], mean_bps_drag[0], float(np.percentile(boot_moon, 5))),
        ("Futures 2:1 ATR (`Taker 14 bps, 0.5% risk`)", active_counts[1], *shares[1], mean_bps_drag[1], float(np.percentile(_bootstrap_distribution(fut_a_pnl, 10.0, 500, 4) * 100.0, 5))),
        ("Futures 1:1 ATR (`Taker 14 bps, 0.5% risk`)", active_counts[2], *shares[2], mean_bps_drag[2], float(np.percentile(boot_bt, 5))),
        ("Futures 1:1 ATR (`Maker 8 bps, 0.5% risk`)", active_counts[3], *shares[3], mean_bps_drag[3], float(np.percentile(boot_bm, 5))),
    ]
    md_lines = [
        "# Simulation Showcase & Trade Trace Report",
        "",
        f"Generated directly from real historical market data (`{cfg.symbol}`, `{cfg.train_months[0]}` to `{cfg.train_months[-1]}`, `{n_ev:,}` horizon-scaled CUSUM triggers, mean spacing `{mean_spacing_min:.1f} min`, basis stress p95 `{basis_stress_p95 * 10_000:.2f} bps`, holdout `{cfg.holdout_months[0]}`–`{cfg.holdout_months[-1]}` locked).",
        "",
        "![Empirical Simulation Results](simulation_results.png)",
        "",
        "## Empirical Simulation Comparison (Unfiltered CUSUM Events)",
        "",
        "| Model / Venue Contract | Active Trades | Bust / SL (%) | Timeout (%) | Target / TP (%) | Mean PnL / Trade (%) | Bootstrap p05 (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, cnt, s0, s1, s2, mean_pct, p05_pct in rows_summary:
        md_lines.append(
            f"| {label} | {cnt:,} | {s0:.1f}% | {s1:.1f}% | {s2:.1f}% | {mean_pct:+.3f}% | {p05_pct:+.3f}% |"
        )

    md_lines.extend(
        [
            "",
            "## Sample Real Simulated Trades (First 15 Active Futures Maker Trades)",
            "",
            f"Full `{sample_df.height}`-row sample CSV: [simulation_trades_sample.csv](simulation_trades_sample.csv)",
            "",
            "| Decision UTC | Side | Ref BTC | 15m ATR (bps) | Moon L* | Moon Out | Moon PnL | Fut 8bps Lev | Fut 8bps Out | Fut 8bps Eq PnL |",
            "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: |",
        ]
    )
    for row in sample_df.head(15).iter_rows(named=True):
        m_pnl = f"{row['moon_net_pnl']:+.4f}" if row["moon_net_pnl"] is not None else "n/a"
        f_pnl = f"{row['fut_maker_8bps_eq_pnl']:+.5f}" if row["fut_maker_8bps_eq_pnl"] is not None else "n/a"
        atr_s = f"{row['atr_15m_bps']:.2f}" if row["atr_15m_bps"] is not None else "n/a"
        md_lines.append(
            f"| {row['decision_ts_utc']} | {row['side']} | {row['ref_close_usdt']:.2f} | {atr_s} | "
            f"{row['moon_lev_star']}x | {row['moon_outcome']} | {m_pnl} | {row['fut_maker_8bps_lev']:.2f}x | "
            f"{row['fut_maker_8bps_outcome']} | {f_pnl} |"
        )

    md_path = cfg.reports_dir / "SIMULATION_REPORT.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "n_events": n_ev,
        "png_path": str(png_path),
        "md_path": str(md_path),
        "csv_path": str(csv_path),
        "active_counts": active_counts,
        "mean_pnl_pct": mean_bps_drag,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate visual simulation report from cached 9m BTCUSDT data.")
    parser.add_argument("--end-month", default="2026-11")
    parser.add_argument("--sample-limit", type=int, default=100)
    args = parser.parse_args()
    cfg = Gate1aConfig.default_12m_window(end_month=args.end_month)
    res = generate_simulation_showcase(cfg, sample_limit=args.sample_limit)
    print(f"Generated showcase for {res['n_events']} events -> {res['png_path']}, {res['md_path']}")


if __name__ == "__main__":
    main()
