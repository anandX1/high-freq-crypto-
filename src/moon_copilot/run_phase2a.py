from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl

from moon_copilot.config import Gate1aConfig, LOCKED_FEATURES
from moon_copilot.eval.metrics import compute_pbo_from_matrix, deflated_sharpe_ratio
from moon_copilot.eval.model_runner import run_cpcv_lightgbm
from moon_copilot.eval.trial_ledger import append_trial_record
from moon_copilot.features.cusum import compute_mean_spacing_min, sample_cusum_events
from moon_copilot.features.pit_features import build_1m_feature_panel
from moon_copilot.run_gate1a import _compute_basis_stress_p95, _fmt_float, _load_concat_parquet
from moon_copilot.sim.futures_sim import FuturesContractParams, simulate_futures_events_1s

PRIMARY_CFGA_SCENARIO = "cfgA_2to1_taker_14bps_1s"
PRIMARY_CFGA_LAG_SCENARIO = "cfgA_2to1_taker_14bps_2s"
PRIMARY_CFGB_SCENARIO = "cfgB_1to1_taker_14bps_1s"
PRIMARY_CFGB_LAG_SCENARIO = "cfgB_1to1_taker_14bps_2s"
COMPRESSED_CFGA_SCENARIO = f"{PRIMARY_CFGA_SCENARIO}_compressed"

_LOGGED_TRIAL_SPECS: tuple[tuple[str, str], ...] = (
    (PRIMARY_CFGA_SCENARIO, "config_A_2to1"),
    (PRIMARY_CFGB_SCENARIO, "config_B_1to1"),
    (COMPRESSED_CFGA_SCENARIO, "config_A_2to1_compressed_atr40"),
)


def _build_phase2a_scenarios(
    horizon_sec: int, basis_stress_p95: float
) -> list[tuple[str, FuturesContractParams, int]]:
    """Construct pre-registered Config A (2:1) and Config B (1:1) futures fee/latency scenarios."""
    return [
        (
            "cfgA_2to1_maker_8bps_1s",
            FuturesContractParams(
                k_tp=2.0,
                k_sl=1.0,
                horizon_sec=horizon_sec,
                cost_entry=0.0002,
                cost_exit_tp=0.0002,
                cost_exit_sl=0.0006,
                cost_exit_timeout=0.0006,
                basis_stress=0.0,
            ),
            1000,
        ),
        (
            PRIMARY_CFGA_SCENARIO,
            FuturesContractParams(
                k_tp=2.0,
                k_sl=1.0,
                horizon_sec=horizon_sec,
                cost_entry=0.0007,
                cost_exit_tp=0.0007,
                cost_exit_sl=0.0007,
                cost_exit_timeout=0.0007,
                basis_stress=0.0,
            ),
            1000,
        ),
        (
            PRIMARY_CFGA_LAG_SCENARIO,
            FuturesContractParams(
                k_tp=2.0,
                k_sl=1.0,
                horizon_sec=horizon_sec,
                cost_entry=0.0007,
                cost_exit_tp=0.0007,
                cost_exit_sl=0.0007,
                cost_exit_timeout=0.0007,
                basis_stress=0.0,
            ),
            2000,
        ),
        (
            "cfgA_2to1_stress_20bps_1s",
            FuturesContractParams(
                k_tp=2.0,
                k_sl=1.0,
                horizon_sec=horizon_sec,
                cost_entry=0.0010,
                cost_exit_tp=0.0010,
                cost_exit_sl=0.0010,
                cost_exit_timeout=0.0010,
                basis_stress=0.0,
            ),
            1000,
        ),
        (
            "cfgA_2to1_taker_14bps_basis_stress",
            FuturesContractParams(
                k_tp=2.0,
                k_sl=1.0,
                horizon_sec=horizon_sec,
                cost_entry=0.0007,
                cost_exit_tp=0.0007,
                cost_exit_sl=0.0007,
                cost_exit_timeout=0.0007,
                basis_stress=basis_stress_p95,
            ),
            1000,
        ),
        (
            "cfgB_1to1_maker_8bps_1s",
            FuturesContractParams(
                k_tp=1.5,
                k_sl=1.5,
                horizon_sec=horizon_sec,
                cost_entry=0.0002,
                cost_exit_tp=0.0002,
                cost_exit_sl=0.0006,
                cost_exit_timeout=0.0006,
                basis_stress=0.0,
            ),
            1000,
        ),
        (
            PRIMARY_CFGB_SCENARIO,
            FuturesContractParams(
                k_tp=1.5,
                k_sl=1.5,
                horizon_sec=horizon_sec,
                cost_entry=0.0007,
                cost_exit_tp=0.0007,
                cost_exit_sl=0.0007,
                cost_exit_timeout=0.0007,
                basis_stress=0.0,
            ),
            1000,
        ),
        (
            PRIMARY_CFGB_LAG_SCENARIO,
            FuturesContractParams(
                k_tp=1.5,
                k_sl=1.5,
                horizon_sec=horizon_sec,
                cost_entry=0.0007,
                cost_exit_tp=0.0007,
                cost_exit_sl=0.0007,
                cost_exit_timeout=0.0007,
                basis_stress=0.0,
            ),
            2000,
        ),
    ]


def _run_single_futures_scenario(
    ts_1s: np.ndarray,
    hi_1s: np.ndarray,
    lo_1s: np.ndarray,
    cl_1s: np.ndarray,
    fund_ts: np.ndarray,
    fund_rates: np.ndarray,
    dec_ts: np.ndarray,
    sides: np.ndarray,
    atrs: np.ndarray,
    X: np.ndarray,
    delay_ms: int,
    params: FuturesContractParams,
    embargo_ms: int,
) -> dict:
    """Simulate 1s ATR triple-barrier paths, run purged CPCV LightGBM, and compute skip/sizing metrics."""
    n_in = int(len(dec_ts))
    delay_arr = np.full(n_in, delay_ms, dtype=np.int64)
    outcomes, pnls, exit_ts, levs = simulate_futures_events_1s(
        ts_1s,
        hi_1s,
        lo_1s,
        cl_1s,
        fund_ts,
        fund_rates,
        dec_ts,
        sides,
        atrs,
        delay_arr,
        params,
    )
    metrics = run_cpcv_lightgbm(
        X,
        outcomes,
        pnls,
        dec_ts + delay_arr,
        exit_ts,
        embargo_ms=embargo_ms,
    )
    sub_fee_mask = (
        (~np.isfinite(atrs))
        | (atrs <= 0.0)
        | ((params.k_sl * atrs) <= (params.cost_entry + params.cost_exit_sl))
    )
    n_sub_fee_skips = int(np.sum(sub_fee_mask)) if n_in > 0 else 0
    no_trade_pct = float(100.0 * n_sub_fee_skips / n_in) if n_in > 0 else float("nan")
    finite_pnls = pnls[np.isfinite(pnls)]
    active_levs = levs[levs > 0.0]

    metrics["n_cusum_events"] = n_in
    metrics["n_sub_fee_skips"] = n_sub_fee_skips
    metrics["no_trade_pct"] = no_trade_pct
    metrics["unfiltered_ev"] = (
        float(np.mean(finite_pnls)) if len(finite_pnls) > 0 else float("nan")
    )
    metrics["median_notional_lev"] = (
        float(np.median(active_levs)) if len(active_levs) > 0 else 0.0
    )
    return metrics


def _passes_futures_gate(base_m: dict, lag_m: dict) -> bool:
    """Evaluate the pre-registered Phase 2a pass threshold under 14 bps taker costs (1s + 2s lag)."""
    return bool(
        math.isfinite(float(base_m["n_eff"]))
        and float(base_m["n_eff"]) >= 1000.0
        and math.isfinite(float(base_m["brier_skill_score"]))
        and float(base_m["brier_skill_score"]) > 0.0
        and math.isfinite(float(base_m["realized_ev_mean"]))
        and float(base_m["realized_ev_mean"]) > 0.0
        and math.isfinite(float(base_m["bootstrap_p05_ev"]))
        and float(base_m["bootstrap_p05_ev"]) > 0.0
        and math.isfinite(float(lag_m["realized_ev_mean"]))
        and float(lag_m["realized_ev_mean"]) > 0.0
    )


def _format_summary_markdown(cfg: Gate1aConfig, summary: dict) -> str:
    """Render the human-readable Phase 2a perpetual futures pilot report."""
    results = summary["scenarios"]
    cfg_a = results[PRIMARY_CFGA_SCENARIO]
    cfg_b = results[PRIMARY_CFGB_SCENARIO]
    lines = [
        f"# Phase 2a Perpetual Futures Pilot Report ({cfg.symbol} {cfg.horizon_min}m ATR Triple-Barrier)",
        "",
        f"- **Verdict:** `{summary['verdict']}`",
        (
            f"- **CUSUM Events:** `{summary['n_events']}` "
            f"(`mean spacing = {_fmt_float(summary['mean_spacing_min'], 1)} min`, "
            f"`basis stress p95 = {summary['basis_stress_p95_bps']:.2f} bps`)"
        ),
        (
            f"- **DSR / PBO (across scenarios):** "
            f"`DSR (Config A) = {summary['dsr_cfgA']:.3f}`, "
            f"`DSR (Config B) = {summary['dsr_cfgB']:.3f}`, "
            f"`DSR (Best Primary) = {summary['dsr_across_scenarios']:.3f}`, "
            f"`PBO = {summary['pbo_across_scenarios']:.3f}`"
        ),
        (
            f"- **Config A (`{PRIMARY_CFGA_SCENARIO}`):** "
            f"`Active = {int(cfg_a['n_events'])}`, `% NO-TRADE = {_fmt_float(float(cfg_a['no_trade_pct']), 2)}%`, "
            f"`Med Lev = {_fmt_float(float(cfg_a['median_notional_lev']), 2)}x`, "
            f"`N_eff = {_fmt_float(float(cfg_a['n_eff']), 1)}`, "
            f"`BSS = {_fmt_float(float(cfg_a['brier_skill_score']))}`, "
            f"`Realized EV = {_fmt_float(float(cfg_a['realized_ev_mean']), 5)}`, "
            f"`Boot p05 EV = {_fmt_float(float(cfg_a['bootstrap_p05_ev']), 5)}`, "
            f"`Unfiltered EV = {_fmt_float(float(cfg_a['unfiltered_ev']), 5)}`, "
            f"`DSR = {float(cfg_a['dsr_across_scenarios']):.3f}`"
        ),
        (
            f"- **Config B (`{PRIMARY_CFGB_SCENARIO}`):** "
            f"`Active = {int(cfg_b['n_events'])}`, `% NO-TRADE = {_fmt_float(float(cfg_b['no_trade_pct']), 2)}%`, "
            f"`Med Lev = {_fmt_float(float(cfg_b['median_notional_lev']), 2)}x`, "
            f"`N_eff = {_fmt_float(float(cfg_b['n_eff']), 1)}`, "
            f"`BSS = {_fmt_float(float(cfg_b['brier_skill_score']))}`, "
            f"`Realized EV = {_fmt_float(float(cfg_b['realized_ev_mean']), 5)}`, "
            f"`Boot p05 EV = {_fmt_float(float(cfg_b['bootstrap_p05_ev']), 5)}`, "
            f"`Unfiltered EV = {_fmt_float(float(cfg_b['unfiltered_ev']), 5)}`, "
            f"`DSR = {float(cfg_b['dsr_across_scenarios']):.3f}`"
        ),
        "",
        "| Scenario | Active | % NO-TRADE | N_eff | Med Lev | Taken | BSS | TP Recall | Realized EV | Boot p05 EV | Unfiltered EV | DSR |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sc_name, m in results.items():
        lines.append(
            f"| `{sc_name}` | {int(m['n_events'])} | {_fmt_float(float(m['no_trade_pct']), 2)}% | "
            f"{_fmt_float(float(m['n_eff']), 1)} | {_fmt_float(float(m['median_notional_lev']), 2)}x | "
            f"{int(m['n_taken'])} | {_fmt_float(float(m['brier_skill_score']))} | "
            f"{_fmt_float(float(m['target_recall']), 3)} | "
            f"{_fmt_float(float(m['realized_ev_mean']), 5)} | "
            f"{_fmt_float(float(m['bootstrap_p05_ev']), 5)} | "
            f"{_fmt_float(float(m['unfiltered_ev']), 5)} | "
            f"{_fmt_float(float(m['dsr_across_scenarios']), 3)} |"
        )
    return "\n".join(lines) + "\n"


def _append_phase2a_trials(cfg: Gate1aConfig, summary: dict) -> None:
    """Append every evaluated pre-registered Phase 2a config (A, B, compressed) to trial_ledger.jsonl."""
    ledger_path = cfg.reports_dir / "trial_ledger.jsonl"
    results = summary["scenarios"]
    for sc_key, config_name in _LOGGED_TRIAL_SPECS:
        if sc_key not in results:
            continue
        m = results[sc_key]
        append_trial_record(
            ledger_path,
            {
                "trial_name": f"phase2a_{sc_key}",
                "symbol": cfg.symbol,
                "horizon_min": int(cfg.horizon_min),
                "config_name": config_name,
                "verdict": summary["verdict"],
                "n_cusum_events": int(m["n_cusum_events"]),
                "n_events": int(m["n_events"]),
                "no_trade_pct": float(m["no_trade_pct"]),
                "median_notional_lev": float(m["median_notional_lev"]),
                "n_eff": float(m["n_eff"]),
                "n_taken": int(m["n_taken"]),
                "bss": float(m["brier_skill_score"]),
                "target_recall": float(m["target_recall"]),
                "realized_ev_mean": float(m["realized_ev_mean"]),
                "bootstrap_p05_ev": float(m["bootstrap_p05_ev"]),
                "unfiltered_ev": float(m["unfiltered_ev"]),
                "oos_sharpe": float(m["oos_sharpe"]),
                "dsr_across_scenarios": float(m["dsr_across_scenarios"]),
                "pbo_across_scenarios": float(summary["pbo_across_scenarios"]),
            },
        )


def evaluate_phase2a(cfg: Gate1aConfig, log_trials: bool = True) -> dict:
    """Run the pre-registered Phase 2a perpetual futures falsification pilot on months 1-9."""
    if set(cfg.train_months).intersection(cfg.holdout_months):
        raise ValueError("Holdout lock violated: train_months overlaps holdout_months")
    cfg.validate_holdout_lock(cfg.train_end_ms)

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
    events = sample_cusum_events(
        panel,
        horizon_min=cfg.horizon_min,
        cusum_c=cfg.cusum_c,
        cooldown_min=cfg.horizon_min,
        include_atr=True,
    )

    ts_1s = spot_1s["ts_ms"].to_numpy()
    hi_1s = spot_1s["high"].to_numpy()
    lo_1s = spot_1s["low"].to_numpy()
    cl_1s = spot_1s["close"].to_numpy()
    fund_ts = funding["ts_ms"].to_numpy()
    fund_rates = funding["funding_rate"].to_numpy()

    dec_ts = events["decision_ts_ms"].to_numpy()
    sides = events["side"].to_numpy()
    atrs = events["atr_15m_pct"].fill_null(float("nan")).to_numpy()
    X = events.select(list(LOCKED_FEATURES)).to_numpy()
    n_ev = int(len(dec_ts))
    embargo_ms = cfg.horizon_min * 60_000
    mean_spacing_min = compute_mean_spacing_min(events)

    scenarios = _build_phase2a_scenarios(cfg.horizon_min * 60, basis_stress_p95)
    scenario_by_name = {name: (params, delay_ms) for name, params, delay_ms in scenarios}
    results: dict[str, dict] = {}
    scenario_names: list[str] = []
    sharpes: list[float] = []
    fold_sharpe_cols: list[np.ndarray] = []

    for sc_name, params, delay_ms in scenarios:
        sc_metrics = _run_single_futures_scenario(
            ts_1s,
            hi_1s,
            lo_1s,
            cl_1s,
            fund_ts,
            fund_rates,
            dec_ts,
            sides,
            atrs,
            X,
            delay_ms,
            params,
            embargo_ms,
        )
        results[sc_name] = sc_metrics
        scenario_names.append(sc_name)
        sharpes.append(float(sc_metrics["oos_sharpe"]))
        fold_sharpe_cols.append(sc_metrics["fold_sharpes"])

    # Pre-registered volatility-compression subset (atr_pct_rank_24h < 0.40) on Config A primary gate.
    comp_mask = events["atr_pct_rank_24h"].fill_null(1.0).to_numpy() < 0.40
    if int(np.sum(comp_mask)) >= 60:
        primary_a_params, primary_a_delay = scenario_by_name[PRIMARY_CFGA_SCENARIO]
        comp_metrics = _run_single_futures_scenario(
            ts_1s,
            hi_1s,
            lo_1s,
            cl_1s,
            fund_ts,
            fund_rates,
            dec_ts[comp_mask],
            sides[comp_mask],
            atrs[comp_mask],
            X[comp_mask],
            primary_a_delay,
            primary_a_params,
            embargo_ms,
        )
        results[COMPRESSED_CFGA_SCENARIO] = comp_metrics
        scenario_names.append(COMPRESSED_CFGA_SCENARIO)
        sharpes.append(float(comp_metrics["oos_sharpe"]))

    sharpes_arr = np.asarray(sharpes, dtype=np.float64)
    for idx, sc_name in enumerate(scenario_names):
        m = results[sc_name]
        m["dsr_across_scenarios"] = deflated_sharpe_ratio(
            sharpes_arr,
            idx,
            int(m["n_taken"]),
        )

    pass_a = _passes_futures_gate(
        results[PRIMARY_CFGA_SCENARIO],
        results[PRIMARY_CFGA_LAG_SCENARIO],
    )
    pass_b = _passes_futures_gate(
        results[PRIMARY_CFGB_SCENARIO],
        results[PRIMARY_CFGB_LAG_SCENARIO],
    )
    verdict = "GO_TO_PHASE_2B" if (pass_a or pass_b) else "KILL_1M_FEATURES_NEED_ORDERBOOK"

    min_folds = min(len(c) for c in fold_sharpe_cols) if fold_sharpe_cols else 0
    if min_folds >= 2 and len(fold_sharpe_cols) >= 2:
        pbo_mat = np.column_stack([c[:min_folds] for c in fold_sharpe_cols])
        pbo_val = compute_pbo_from_matrix(pbo_mat) if np.all(np.isfinite(pbo_mat)) else 1.0
    else:
        pbo_val = 1.0

    dsr_a = float(results[PRIMARY_CFGA_SCENARIO]["dsr_across_scenarios"])
    dsr_b = float(results[PRIMARY_CFGB_SCENARIO]["dsr_across_scenarios"])
    if pass_b and not pass_a:
        dsr_val = dsr_b
    elif pass_a and not pass_b:
        dsr_val = dsr_a
    else:
        dsr_val = max(dsr_a, dsr_b)

    summary = {
        "verdict": verdict,
        "n_events": n_ev,
        "mean_spacing_min": mean_spacing_min,
        "basis_stress_p95_bps": basis_stress_p95 * 10_000.0,
        "no_trade_pct_cfgA": float(results[PRIMARY_CFGA_SCENARIO]["no_trade_pct"]),
        "no_trade_pct_cfgB": float(results[PRIMARY_CFGB_SCENARIO]["no_trade_pct"]),
        "dsr_cfgA": dsr_a,
        "dsr_cfgB": dsr_b,
        "dsr_across_scenarios": dsr_val,
        "pbo_across_scenarios": pbo_val,
        "pass_cfgA": pass_a,
        "pass_cfgB": pass_b,
        "scenarios": results,
    }

    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    (cfg.reports_dir / "phase2a_summary.md").write_text(
        _format_summary_markdown(cfg, summary),
        encoding="utf-8",
    )

    if log_trials:
        _append_phase2a_trials(cfg, summary)

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running the Phase 2a BTCUSDT perpetual futures pilot."""
    parser = argparse.ArgumentParser(
        description="Run Phase 2a BTCUSDT perpetual futures falsification pilot."
    )
    parser.add_argument("--end-month", default="2026-11")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--no-log-trials", action="store_true")
    args = parser.parse_args(argv)

    cfg = Gate1aConfig.default_12m_window(
        end_month=args.end_month,
        data_dir=args.data_dir,
        reports_dir=args.reports_dir,
    )
    out = evaluate_phase2a(cfg, log_trials=not args.no_log_trials)
    print(f"Phase 2a Verdict: {out['verdict']} (events={out['n_events']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
