from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl

from moon_copilot.config import Gate1aConfig, LOCKED_FEATURES
from moon_copilot.data.downloader import download_gate1a_data
from moon_copilot.eval.metrics import compute_pbo_from_matrix, deflated_sharpe_ratio
from moon_copilot.eval.model_runner import run_cpcv_lightgbm
from moon_copilot.eval.trial_ledger import append_trial_record
from moon_copilot.features.cusum import compute_mean_spacing_min, sample_cusum_events
from moon_copilot.features.pit_features import build_1m_feature_panel, compute_leverage_star
from moon_copilot.sim.contract_sim import (
    ContractParams,
    apply_india_tax_regime,
    simulate_events_1s,
)

TAX_REGIMES: tuple[str, ...] = ("zero", "net_30", "gross_30_no_offset")
BASELINE_SCENARIOS: tuple[str, ...] = (
    "auto_tp_varA_f10_p95",
    "auto_tp_varB_f10_p95",
    "manual_varA_f10_p95",
    "manual_varB_f10_p95",
)
PRIMARY_SCENARIO = "manual_varA_f10_p95"


def _load_concat_parquet(cfg: Gate1aConfig, subdir: str) -> pl.DataFrame:
    """Load, validate against holdout lock, deduplicate, and sort monthly Parquets for one dataset."""
    target_dir = cfg.data_dir / subdir / cfg.symbol
    files = sorted(target_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {target_dir}")

    holdout_set = set(cfg.holdout_months)
    for f in files:
        if f.stem in holdout_set:
            raise ValueError(
                f"Holdout lock violated: holdout month archive {f.name} present in {target_dir}"
            )
        max_ts = pl.scan_parquet(f).select(pl.col("ts_ms").max()).collect().item()
        if max_ts is not None:
            cfg.validate_holdout_lock(int(max_ts))

    df = (
        pl.concat([pl.read_parquet(f) for f in files])
        .unique(subset=["ts_ms"], keep="last")
        .sort("ts_ms")
    )
    if df.height > 0:
        cfg.validate_holdout_lock(int(df["ts_ms"].max()))
        if "close_ts_ms" in df.columns:
            cfg.validate_holdout_lock(int(df["close_ts_ms"].max()))
    return df


def _compute_basis_stress_p95(spot_1m: pl.DataFrame, fut_1m: pl.DataFrame) -> float:
    """Estimate conservative 95th-percentile 1m Spot-vs-Futures relative high/low/close divergence."""
    basis_join = spot_1m.select(["ts_ms", "high", "low", "close"]).join(
        fut_1m.select(["ts_ms", "high", "low", "close"]),
        on="ts_ms",
        how="inner",
        suffix="_f",
    )
    if basis_join.height == 0:
        return 0.0005

    rel_div = basis_join.select(
        pl.max_horizontal(
            pl.when(pl.col("close") > 0.0)
            .then((pl.col("close_f") - pl.col("close")).abs() / pl.col("close"))
            .otherwise(None),
            pl.when(pl.col("high") > 0.0)
            .then((pl.col("high_f") - pl.col("high")).abs() / pl.col("high"))
            .otherwise(None),
            pl.when(pl.col("low") > 0.0)
            .then((pl.col("low_f") - pl.col("low")).abs() / pl.col("low"))
            .otherwise(None),
        ).alias("rel_div")
    )["rel_div"].to_numpy()
    finite = rel_div[np.isfinite(rel_div)]
    return float(np.percentile(finite, 95)) if len(finite) > 0 else 0.0005


def _sample_lognormal_delays_ms(
    n: int, median_s: float, p95_s: float, seed: int
) -> np.ndarray:
    """Draw non-negative reaction delays (ms) calibrated to target median and p95 seconds."""
    if n <= 0:
        return np.empty(0, dtype=np.int64)
    if median_s <= 0.0:
        return np.zeros(n, dtype=np.int64)
    mu = math.log(median_s)
    sigma = max(0.01, (math.log(p95_s) - mu) / 1.6448536269514722)
    rng = np.random.default_rng(seed)
    return (rng.lognormal(mean=mu, sigma=sigma, size=n) * 1000.0).astype(np.int64)


def _safe_nanmean(arr: np.ndarray) -> float:
    finite = arr[np.isfinite(arr)]
    return float(np.mean(finite)) if len(finite) > 0 else float("nan")


def _safe_worst_case(values: Sequence[float]) -> float:
    """Return strict minimum across scenarios, propagating NaN if any scenario is non-finite."""
    if not values or not all(math.isfinite(float(v)) for v in values):
        return float("nan")
    return min(float(v) for v in values)


def _summarize_leverage_array(lev_arr: np.ndarray) -> dict[str, float | int]:
    n_total = int(len(lev_arr))
    n_no_trade = int(np.sum(lev_arr == 0))
    n_active = int(np.sum(lev_arr > 0))
    no_trade_pct = float(100.0 * n_no_trade / n_total) if n_total > 0 else float("nan")
    median_active = float(np.median(lev_arr[lev_arr > 0])) if n_active > 0 else 0.0
    return {
        "n_total": n_total,
        "n_active": n_active,
        "n_no_trade": n_no_trade,
        "no_trade_pct": no_trade_pct,
        "median_leverage_star": median_active,
    }


def _compute_leverage_sensitivity(
    events_all: pl.DataFrame, cfg: Gate1aConfig
) -> dict[str, dict[str, float | int]]:
    """Compute % NO-TRADE and median active L* across sigma_short, sigma_24h, and sigma_safe."""
    s_short_vals = [
        float("nan") if v is None else float(v) for v in events_all["sigma_short"].to_list()
    ]
    s_24h_vals = [
        float("nan") if v is None else float(v) for v in events_all["sigma_24h"].to_list()
    ]
    lev_short = np.array(
        [
            compute_leverage_star(v, v, cfg.leverage_k, cfg.min_leverage, cfg.max_leverage)
            for v in s_short_vals
        ],
        dtype=np.int32,
    )
    lev_24h = np.array(
        [
            compute_leverage_star(v, v, cfg.leverage_k, cfg.min_leverage, cfg.max_leverage)
            for v in s_24h_vals
        ],
        dtype=np.int32,
    )
    lev_safe = events_all["leverage_star"].to_numpy().astype(np.int32, copy=False)
    return {
        "sigma_short": _summarize_leverage_array(lev_short),
        "sigma_24h": _summarize_leverage_array(lev_24h),
        "sigma_safe": _summarize_leverage_array(lev_safe),
    }


def _build_scenarios(
    cfg: Gate1aConfig, basis_stress_p95: float
) -> list[tuple[str, ContractParams, str]]:
    """Construct the pre-registered Gate 1a contract and latency stress scenario matrix."""
    horizon_sec = cfg.horizon_min * 60
    common_kwargs = {
        "target_g": cfg.target_g,
        "horizon_sec": horizon_sec,
        "fee_open": cfg.fee_open,
        "basis_stress": basis_stress_p95,
    }
    return [
        (
            "auto_tp_varA_f10_p95",
            ContractParams(
                **common_kwargs,
                fee_perf=0.10,
                fee_inside=False,
                d_entry=0.0002,
                d_exit=0.0002,
                manual_close=False,
            ),
            "p95_6s",
        ),
        (
            "auto_tp_varB_f10_p95",
            ContractParams(
                **common_kwargs,
                fee_perf=0.10,
                fee_inside=True,
                d_entry=0.0002,
                d_exit=0.0002,
                manual_close=False,
            ),
            "p95_6s",
        ),
        (
            "manual_varA_f10_p95",
            ContractParams(
                **common_kwargs,
                fee_perf=0.10,
                fee_inside=False,
                d_entry=0.0002,
                d_exit=0.0002,
                manual_close=True,
                p_miss=0.05,
            ),
            "p95_6s",
        ),
        (
            "manual_varB_f10_p95",
            ContractParams(
                **common_kwargs,
                fee_perf=0.10,
                fee_inside=True,
                d_entry=0.0002,
                d_exit=0.0002,
                manual_close=True,
                p_miss=0.05,
            ),
            "p95_6s",
        ),
        (
            "manual_varB_f15_p95",
            ContractParams(
                **common_kwargs,
                fee_perf=0.15,
                fee_inside=True,
                d_entry=0.0002,
                d_exit=0.0002,
                manual_close=True,
                p_miss=0.05,
            ),
            "p95_6s",
        ),
        (
            "manual_varA_f20_10s",
            ContractParams(
                **common_kwargs,
                fee_perf=0.20,
                fee_inside=False,
                d_entry=0.0003,
                d_exit=0.0003,
                manual_close=True,
                p_miss=0.10,
            ),
            "stress_10s",
        ),
    ]


def _run_single_scenario(
    ts_1s: np.ndarray,
    hi_1s: np.ndarray,
    lo_1s: np.ndarray,
    cl_1s: np.ndarray,
    dec_ts: np.ndarray,
    sides: np.ndarray,
    levs: np.ndarray,
    X: np.ndarray,
    d_ent: np.ndarray,
    d_ext: np.ndarray,
    miss: np.ndarray,
    params: ContractParams,
    embargo_ms: int,
) -> dict:
    """Simulate 1s continuous barriers, evaluate purged CPCV LightGBM, and compute 3-regime tax EV."""
    outcomes, pnls, exit_ts = simulate_events_1s(
        ts_1s,
        hi_1s,
        lo_1s,
        cl_1s,
        dec_ts,
        sides,
        levs,
        d_ent,
        d_ext,
        miss,
        params,
    )
    eval_metrics = run_cpcv_lightgbm(
        X,
        outcomes,
        pnls,
        dec_ts + d_ent,
        exit_ts,
        embargo_ms=embargo_ms,
    )
    tax_ev = {
        reg: _safe_nanmean(apply_india_tax_regime(pnls, reg)) if len(dec_ts) > 0 else float("nan")
        for reg in TAX_REGIMES
    }
    eval_metrics["unfiltered_tax_ev"] = tax_ev
    return eval_metrics


def _fmt_float(val: float, digits: int = 4) -> str:
    return f"{val:.{digits}f}" if math.isfinite(val) else "nan"


def _format_summary_markdown(cfg: Gate1aConfig, summary: dict) -> str:
    """Render the human-readable Gate 1a pilot report markdown."""
    wc = summary["worst_case_baseline"]
    sens = summary["leverage_sensitivity"]
    lines = [
        f"# Gate 1a Pilot Report ({cfg.symbol} {cfg.horizon_min}m +{cfg.target_g * 100:.0f}% k={cfg.leverage_k:.1f})",
        "",
        f"- **Verdict:** `{summary['verdict']}`",
        (
            f"- **CUSUM Events:** `{summary['n_events']}` active (`L* > 0`) out of "
            f"`{summary['n_cusum_raw']}` triggers (`% NO-TRADE = {summary['no_trade_pct']:.2f}%`, "
            f"`mean spacing = {_fmt_float(summary['mean_spacing_min'], 1)} min`, "
            f"`median L* = {summary['median_leverage_star']:.0f}x`)"
        ),
        f"- **Basis Stress p95 (Spot vs Futures 1m):** `{summary['basis_stress_p95_bps']:.2f} bps`",
        (
            f"- **DSR / PBO (across scenarios):** "
            f"`DSR = {summary['dsr_across_scenarios']:.3f}`, `PBO = {summary['pbo_across_scenarios']:.3f}`"
        ),
        (
            f"- **Worst-Case Baseline (Auto-TP & Manual-Close, Variants A/B, f_perf=10%, p95=6s):** "
            f"`N_eff = {_fmt_float(wc['n_eff'], 1)}`, `BSS = {_fmt_float(wc['brier_skill_score'])}`, "
            f"`Target Recall = {_fmt_float(wc['target_recall'], 3)}`, "
            f"`Realized EV = {_fmt_float(wc['realized_ev_mean'])}` (vs RW `{wc['rw_baseline_ev']:.4f}`), "
            f"`Boot p05 EV = {_fmt_float(wc['bootstrap_p05_ev'])}`"
        ),
        "",
        "## Leverage & % NO-TRADE Sensitivity (CUSUM Triggers)",
        "",
        "| Volatility Estimator | Total Triggers | Active (`L* > 0`) | NO-TRADE (`L* == 0`) | % NO-TRADE | Median `L*` (Active) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for vol_name in ("sigma_short", "sigma_24h", "sigma_safe"):
        s = sens[vol_name]
        lines.append(
            f"| `{vol_name}` | {s['n_total']} | {s['n_active']} | {s['n_no_trade']} | "
            f"{_fmt_float(float(s['no_trade_pct']), 2)}% | {float(s['median_leverage_star']):.0f}x |"
        )

    lines.extend(
        [
            "",
            "## Stress Scenario & India Tax Matrix",
            "",
            "| Scenario | N_eff | Taken | BSS | Target Recall | Realized EV | Boot p05 EV | Unfiltered Tax EV (0% / net30 / gross30) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for name, m in summary["scenarios"].items():
        t = m.get("unfiltered_tax_ev", {})
        tax_cell = (
            f"{_fmt_float(float(t.get('zero', float('nan'))))} / "
            f"{_fmt_float(float(t.get('net_30', float('nan'))))} / "
            f"{_fmt_float(float(t.get('gross_30_no_offset', float('nan'))))}"
            if t
            else "n/a"
        )
        lines.append(
            f"| `{name}` | {_fmt_float(float(m['n_eff']), 1)} | {int(m['n_taken'])} | "
            f"{_fmt_float(float(m['brier_skill_score']))} | {_fmt_float(float(m['target_recall']), 3)} | "
            f"{_fmt_float(float(m['realized_ev_mean']))} | {_fmt_float(float(m['bootstrap_p05_ev']))} | {tax_cell} |"
        )
    return "\n".join(lines) + "\n"


def _append_gate1a_trials(cfg: Gate1aConfig, summary: dict) -> None:
    """Append pre-registered Gate 1a trials cleanly to trial_ledger.jsonl."""
    ledger_path = cfg.reports_dir / "trial_ledger.jsonl"
    results = summary["scenarios"]
    primary = results[PRIMARY_SCENARIO]
    append_trial_record(
        ledger_path,
        {
            "trial_name": "gate1a_btc_30m_200pct_k3_unconditioned",
            "symbol": cfg.symbol,
            "horizon_min": int(cfg.horizon_min),
            "target_g": float(cfg.target_g),
            "leverage_k": float(cfg.leverage_k),
            "verdict": summary["verdict"],
            "n_cusum_raw": int(summary["n_cusum_raw"]),
            "n_events": int(summary["n_events"]),
            "no_trade_pct": float(summary["no_trade_pct"]),
            "median_leverage_star": float(summary["median_leverage_star"]),
            "n_eff": float(primary["n_eff"]),
            "bss": float(primary["brier_skill_score"]),
            "target_recall": float(primary["target_recall"]),
            "realized_ev_mean": float(primary["realized_ev_mean"]),
            "bootstrap_p05_ev": float(primary["bootstrap_p05_ev"]),
            "oos_sharpe": float(primary["oos_sharpe"]),
            "dsr_across_scenarios": float(summary["dsr_across_scenarios"]),
            "pbo_across_scenarios": float(summary["pbo_across_scenarios"]),
            "unfiltered_tax_ev": primary["unfiltered_tax_ev"],
        },
    )
    comp_key = f"{PRIMARY_SCENARIO}_compressed"
    if comp_key in results:
        cm = results[comp_key]
        append_trial_record(
            ledger_path,
            {
                "trial_name": "gate1a_btc_30m_200pct_k3_compressed_atr40",
                "symbol": cfg.symbol,
                "horizon_min": int(cfg.horizon_min),
                "target_g": float(cfg.target_g),
                "leverage_k": float(cfg.leverage_k),
                "n_events": int(cm["n_events"]),
                "n_eff": float(cm["n_eff"]),
                "bss": float(cm["brier_skill_score"]),
                "target_recall": float(cm["target_recall"]),
                "realized_ev_mean": float(cm["realized_ev_mean"]),
                "bootstrap_p05_ev": float(cm["bootstrap_p05_ev"]),
                "oos_sharpe": float(cm["oos_sharpe"]),
                "unfiltered_tax_ev": cm["unfiltered_tax_ev"],
            },
        )


def evaluate_gate1a(
    cfg: Gate1aConfig,
    skip_download: bool = False,
    log_trials: bool = True,
) -> dict:
    """Run the full Gate 1a historical falsification harness on months 1-9 and emit report + trials."""
    if set(cfg.train_months).intersection(cfg.holdout_months):
        raise ValueError("Holdout lock violated: train_months overlaps holdout_months")
    cfg.validate_holdout_lock(cfg.train_end_ms)

    if not skip_download:
        download_gate1a_data(cfg)

    spot_1m = _load_concat_parquet(cfg, "spot_1m")
    fut_1m = _load_concat_parquet(cfg, "futures_1m")
    spot_1s = _load_concat_parquet(cfg, "spot_1s")
    funding = _load_concat_parquet(cfg, "funding")
    metrics = _load_concat_parquet(cfg, "metrics")

    basis_stress_p95 = _compute_basis_stress_p95(spot_1m, fut_1m)

    panel = build_1m_feature_panel(
        spot_1m,
        fut_1m,
        funding,
        metrics,
        horizon_min=cfg.horizon_min,
        leverage_k=cfg.leverage_k,
        min_leverage=cfg.min_leverage,
        max_leverage=cfg.max_leverage,
        feed_latency_ms=cfg.feed_latency_ms,
        oi_max_stale_ms=cfg.oi_max_stale_ms,
    )
    events_all = sample_cusum_events(
        panel,
        horizon_min=cfg.horizon_min,
        cusum_c=cfg.cusum_c,
        cooldown_min=cfg.horizon_min,
    )
    leverage_sensitivity = _compute_leverage_sensitivity(events_all, cfg)
    events = events_all.filter(pl.col("leverage_star") > 0)

    ts_1s = spot_1s["ts_ms"].to_numpy()
    hi_1s = spot_1s["high"].to_numpy()
    lo_1s = spot_1s["low"].to_numpy()
    cl_1s = spot_1s["close"].to_numpy()

    dec_ts = events["decision_ts_ms"].to_numpy()
    sides = events["side"].to_numpy()
    levs = events["leverage_star"].to_numpy()
    X = events.select(list(LOCKED_FEATURES)).to_numpy()

    n_ev = int(len(dec_ts))
    embargo_ms = cfg.horizon_min * 60_000
    mean_spacing_min = compute_mean_spacing_min(events)

    d_ent_p95 = _sample_lognormal_delays_ms(n_ev, 2.5, 6.0, seed=11)
    d_ext_p95 = _sample_lognormal_delays_ms(n_ev, 2.5, 6.0, seed=22)
    d_ent_10s = np.full(n_ev, 10_000, dtype=np.int64)
    d_ext_10s = np.full(n_ev, 10_000, dtype=np.int64)
    u_miss = np.random.default_rng(77).random(n_ev)

    scenarios = _build_scenarios(cfg, basis_stress_p95)
    results: dict[str, dict] = {}
    scenario_names: list[str] = []
    sharpes: list[float] = []
    fold_sharpe_cols: list[np.ndarray] = []

    for sc_name, params, lag_mode in scenarios:
        d_ent = d_ent_p95 if lag_mode == "p95_6s" else d_ent_10s
        d_ext = d_ext_p95 if lag_mode == "p95_6s" else d_ext_10s
        miss = u_miss < params.p_miss

        sc_metrics = _run_single_scenario(
            ts_1s,
            hi_1s,
            lo_1s,
            cl_1s,
            dec_ts,
            sides,
            levs,
            X,
            d_ent,
            d_ext,
            miss,
            params,
            embargo_ms,
        )
        results[sc_name] = sc_metrics
        scenario_names.append(sc_name)
        sharpes.append(float(sc_metrics["oos_sharpe"]))
        fold_sharpe_cols.append(sc_metrics["fold_sharpes"])

    # Pre-registered Trial #2: volatility-compression subset (atr_pct_rank_24h < 0.40) on primary scenario.
    comp_mask = events["atr_pct_rank_24h"].fill_null(1.0).to_numpy() < 0.40
    if int(np.sum(comp_mask)) >= 60:
        primary_params = dict((name, p) for name, p, _ in scenarios)[PRIMARY_SCENARIO]
        comp_metrics = _run_single_scenario(
            ts_1s,
            hi_1s,
            lo_1s,
            cl_1s,
            dec_ts[comp_mask],
            sides[comp_mask],
            levs[comp_mask],
            X[comp_mask],
            d_ent_p95[comp_mask],
            d_ext_p95[comp_mask],
            (u_miss < primary_params.p_miss)[comp_mask],
            primary_params,
            embargo_ms,
        )
        results[f"{PRIMARY_SCENARIO}_compressed"] = comp_metrics
        sharpes.append(float(comp_metrics["oos_sharpe"]))

    baseline_metrics = [results[name] for name in BASELINE_SCENARIOS]
    worst_n_eff = _safe_worst_case([m["n_eff"] for m in baseline_metrics])
    worst_bss = _safe_worst_case([m["brier_skill_score"] for m in baseline_metrics])
    worst_recall = _safe_worst_case([m["target_recall"] for m in baseline_metrics])
    worst_ev = _safe_worst_case([m["realized_ev_mean"] for m in baseline_metrics])
    worst_p05 = _safe_worst_case([m["bootstrap_p05_ev"] for m in baseline_metrics])

    rw_baseline = -(cfg.fee_open + 0.10 * cfg.target_g / (1.0 + cfg.target_g))
    passed = bool(
        math.isfinite(worst_n_eff)
        and worst_n_eff >= 200.0
        and math.isfinite(worst_bss)
        and worst_bss > 0.0
        and math.isfinite(worst_recall)
        and worst_recall > 0.25
        and math.isfinite(worst_ev)
        and worst_ev > rw_baseline
        and math.isfinite(worst_p05)
        and worst_p05 > -0.05
    )
    verdict = "GO_TO_GATE_1B" if passed else "KILL_OR_PIVOT_EXCHANGE"

    min_folds = min(len(c) for c in fold_sharpe_cols) if fold_sharpe_cols else 0
    if min_folds >= 2 and len(fold_sharpe_cols) >= 2:
        pbo_mat = np.column_stack([c[:min_folds] for c in fold_sharpe_cols])
        pbo_val = compute_pbo_from_matrix(pbo_mat) if np.all(np.isfinite(pbo_mat)) else 1.0
    else:
        pbo_val = 1.0

    primary_idx = scenario_names.index(PRIMARY_SCENARIO)
    dsr_val = deflated_sharpe_ratio(
        np.asarray(sharpes, dtype=np.float64),
        primary_idx,
        int(results[PRIMARY_SCENARIO]["n_taken"]),
    )

    summary = {
        "verdict": verdict,
        "n_cusum_raw": int(events_all.height),
        "n_events": n_ev,
        "no_trade_pct": float(leverage_sensitivity["sigma_safe"]["no_trade_pct"]),
        "median_leverage_star": float(leverage_sensitivity["sigma_safe"]["median_leverage_star"]),
        "mean_spacing_min": mean_spacing_min,
        "basis_stress_p95_bps": basis_stress_p95 * 10_000.0,
        "dsr_across_scenarios": dsr_val,
        "pbo_across_scenarios": pbo_val,
        "leverage_sensitivity": leverage_sensitivity,
        "worst_case_baseline": {
            "n_eff": worst_n_eff,
            "brier_skill_score": worst_bss,
            "target_recall": worst_recall,
            "realized_ev_mean": worst_ev,
            "bootstrap_p05_ev": worst_p05,
            "rw_baseline_ev": rw_baseline,
        },
        "scenarios": results,
    }

    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    (cfg.reports_dir / "gate1a_summary.md").write_text(
        _format_summary_markdown(cfg, summary),
        encoding="utf-8",
    )

    if log_trials:
        _append_gate1a_trials(cfg, summary)

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running the Gate 1a pilot falsification harness."""
    parser = argparse.ArgumentParser(description="Run Gate 1a BTCUSDT 30m +200% pilot.")
    parser.add_argument("--end-month", default="2026-11")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--no-log-trials", action="store_true")
    args = parser.parse_args(argv)

    cfg = Gate1aConfig.default_12m_window(
        end_month=args.end_month,
        data_dir=args.data_dir,
        reports_dir=args.reports_dir,
    )
    out = evaluate_gate1a(
        cfg,
        skip_download=args.skip_download,
        log_trials=not args.no_log_trials,
    )
    print(f"Gate 1a Verdict: {out['verdict']} (events={out['n_events']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
