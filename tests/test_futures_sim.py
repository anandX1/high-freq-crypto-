import numpy as np
import pytest

from moon_copilot.sim.futures_sim import (
    OUTCOME_SL,
    OUTCOME_TIMEOUT,
    OUTCOME_TP,
    FuturesContractParams,
    simulate_futures_events_1s,
)


def _flat_1s(n_sec: int = 300, px: float = 100.0):
    ts = np.arange(n_sec, dtype=np.int64) * 1000
    h = np.full(n_sec, px, dtype=np.float64)
    l = np.full(n_sec, px, dtype=np.float64)
    c = np.full(n_sec, px, dtype=np.float64)
    return ts, h, l, c


@pytest.mark.parametrize("side", [1, -1])
def test_sl_first_collision_on_same_second_bar(side: int):
    ts, h, l, c = _flat_1s(200, 100.0)
    # ATR = 0.01 (1%), k_tp=2.0 (+2%), k_sl=1.0 (-1%). Both touched at t=10s -> MUST resolve SL.
    h[10] = 103.0
    l[10] = 97.0
    params = FuturesContractParams(
        k_tp=2.0,
        k_sl=1.0,
        horizon_sec=100,
        cost_entry=0.0005,
        cost_exit_tp=0.0005,
        cost_exit_sl=0.0005,
        cost_exit_timeout=0.0005,
        risk_per_trade=0.005,
        min_leverage=1.0,
        max_leverage=5.0,
    )
    out, pnl, exit_ts, levs = simulate_futures_events_1s(
        ts,
        h,
        l,
        c,
        fund_ts_ms=np.empty(0, dtype=np.int64),
        fund_rates=np.empty(0, dtype=np.float64),
        decision_ts_ms=np.array([0], dtype=np.int64),
        sides=np.array([side], dtype=np.int8),
        atr_15m_pct=np.array([0.01], dtype=np.float64),
        delay_entry_ms=np.array([1000], dtype=np.int64),
        params=params,
    )
    # sl_pct = 0.01 -> raw lev = 0.005 / 0.01 = 0.5 clamped to min_leverage = 1.0
    assert out[0] == OUTCOME_SL
    assert levs[0] == pytest.approx(1.0)
    # Price SL loss = -0.01, total cost = 0.0010 -> -0.0110
    assert pnl[0] == pytest.approx(-0.011)
    assert exit_ts[0] == 10_000


def test_long_short_tp_sl_timeout_asymmetric_costs_and_leverage_clamping():
    ts, h, l, c = _flat_1s(400, 100.0)
    # Event 0 (Long, enter t=1s, ATR=0.002 -> lev=2.5): TP=+0.004 (100.40) hit at t=50s
    h[50] = 100.45
    # Event 1 (Short, enter t=1s, ATR=0.002 -> lev=2.5): SL=+0.002 (100.20) hit at t=50s (no gap past close=100.0)
    # Event 2 (Long, enter t=101s, ATR=0.0005 -> raw lev=10.0 clamped to 5.0): TP=+0.001 (100.10) hit at t=120s
    h[120] = 100.12
    # Event 3 (Short, enter t=101s, ATR=0.0005 -> lev=5.0): SL=+0.0005 (100.05) hit at t=120s
    # Event 4 (Long, enter t=201s, ATR=0.01 -> lev=1.0): Timeout at t=301s, close=100.50 (+50 bps)
    c[301] = 100.50
    # Event 5 (Short, enter t=201s, ATR=0.01 -> lev=1.0): Timeout at t=301s, close=100.50 (-50 bps)

    params = FuturesContractParams(
        k_tp=2.0,
        k_sl=1.0,
        horizon_sec=100,
        cost_entry=0.0001,
        cost_exit_tp=0.00005,
        cost_exit_sl=0.0002,
        cost_exit_timeout=0.0004,
        risk_per_trade=0.005,
        min_leverage=1.0,
        max_leverage=5.0,
    )
    out, pnl, exit_ts, levs = simulate_futures_events_1s(
        ts,
        h,
        l,
        c,
        fund_ts_ms=np.empty(0, dtype=np.int64),
        fund_rates=np.empty(0, dtype=np.float64),
        decision_ts_ms=np.array([0, 0, 100_000, 100_000, 200_000, 200_000], dtype=np.int64),
        sides=np.array([1, -1, 1, -1, 1, -1], dtype=np.int8),
        atr_15m_pct=np.array([0.002, 0.002, 0.0005, 0.0005, 0.01, 0.01], dtype=np.float64),
        delay_entry_ms=np.full(6, 1000, dtype=np.int64),
        params=params,
    )

    assert list(out) == [
        OUTCOME_TP,
        OUTCOME_SL,
        OUTCOME_TP,
        OUTCOME_SL,
        OUTCOME_TIMEOUT,
        OUTCOME_TIMEOUT,
    ]
    assert list(exit_ts) == [50_000, 50_000, 120_000, 120_000, 301_000, 301_000]
    np.testing.assert_allclose(levs, [2.5, 2.5, 5.0, 5.0, 1.0, 1.0])

    # Verify each exit branch uses its distinct exit cost
    assert pnl[0] == pytest.approx(2.5 * (0.004 - 0.0001 - 0.00005))
    assert pnl[1] == pytest.approx(2.5 * (-0.002 - 0.0001 - 0.0002))
    assert pnl[2] == pytest.approx(5.0 * (0.001 - 0.0001 - 0.00005))
    assert pnl[3] == pytest.approx(5.0 * (-0.0005 - 0.0001 - 0.0002))
    assert pnl[4] == pytest.approx(1.0 * (0.005 - 0.0001 - 0.0004))
    assert pnl[5] == pytest.approx(1.0 * (-0.005 - 0.0001 - 0.0004))


def test_funding_strict_half_open_interval_entry_excluded_exit_included():
    ts, h, l, c = _flat_1s(200, 100.0)
    # Entry target 1500ms snaps to entry_actual_ms = 2000ms.
    # TP at t=50s (50_000ms) for Long (h[50]=100.45), Short also hits SL at t=50s (100.45 > 100.20).
    # Timeout event enters at t=100s (100_000ms) and exits at t=150s (150_000ms).
    h[50] = 100.45
    c[150] = 100.10

    # Funding timestamps:
    # - 2_000 == entry_actual_ms of events 0 & 1 -> MUST BE EXCLUDED
    # - 20_000 inside (2_000, 50_000] -> INCLUDED (+0.0002)
    # - 50_000 == exit_ts_ms of events 0 & 1 -> MUST BE INCLUDED (-0.0001 negative funding credits Long, debits Short)
    # - 55_000 > exit_ts_ms -> EXCLUDED from events 0 & 1
    # - 100_000 == entry_actual_ms of event 2 -> EXCLUDED
    # - 150_000 == exit_ts_ms of event 2 -> INCLUDED (+0.0004)
    fund_ts = np.array([2_000, 20_000, 50_000, 55_000, 100_000, 150_000], dtype=np.int64)
    fund_rates = np.array([0.01, 0.0002, -0.0001, 0.02, 0.03, 0.0004], dtype=np.float64)

    params = FuturesContractParams(
        k_tp=2.0,
        k_sl=1.0,
        horizon_sec=50,
        cost_entry=0.0002,
        cost_exit_tp=0.0002,
        cost_exit_sl=0.0006,
        cost_exit_timeout=0.0006,
        risk_per_trade=0.005,
        min_leverage=1.0,
        max_leverage=5.0,
    )
    out, pnl, exit_ts, levs = simulate_futures_events_1s(
        ts,
        h,
        l,
        c,
        fund_ts,
        fund_rates,
        decision_ts_ms=np.array([500, 500, 100_000], dtype=np.int64),
        sides=np.array([1, -1, 1], dtype=np.int8),
        atr_15m_pct=np.array([0.002, 0.002, 0.01], dtype=np.float64),
        delay_entry_ms=np.array([1000, 1000, 0], dtype=np.int64),
        params=params,
    )

    assert list(out) == [OUTCOME_TP, OUTCOME_SL, OUTCOME_TIMEOUT]
    assert list(exit_ts) == [50_000, 50_000, 150_000]
    np.testing.assert_allclose(levs, [2.5, 2.5, 1.0])

    # Net funding in (2_000, 50_000] = +0.0002 + (-0.0001) = +0.0001
    # Long TP: 2.5 * (0.004 - 0.0004 - (+0.0001))
    assert pnl[0] == pytest.approx(2.5 * (0.004 - 0.0004 - 0.0001))
    # Short SL: 2.5 * (-0.002 - 0.0008 - (-0.0001))
    assert pnl[1] == pytest.approx(2.5 * (-0.002 - 0.0008 + 0.0001))
    # Long Timeout: 1.0 * (0.001 - 0.0008 - 0.0004)
    assert pnl[2] == pytest.approx(1.0 * (0.001 - 0.0008 - 0.0004))


def test_sub_fee_and_invalid_atr_skip():
    ts, h, l, c = _flat_1s(100, 100.0)
    h[20] = 101.0

    params = FuturesContractParams(
        k_tp=2.0,
        k_sl=1.0,
        horizon_sec=50,
        cost_entry=0.0007,
        cost_exit_tp=0.0002,
        cost_exit_sl=0.0007,
        cost_exit_timeout=0.0007,
        risk_per_trade=0.005,
        min_leverage=1.0,
        max_leverage=5.0,
    )
    # cost_entry + cost_exit_sl = 0.0014:
    # 0.0 (zero), -0.005 (negative), np.nan, np.inf, 0.0010 (<), 0.0014 (==) MUST skip;
    # 0.0015 (> 0.0014) MUST trade.
    atrs = np.array([0.0, -0.005, np.nan, np.inf, 0.0010, 0.0014, 0.0015], dtype=np.float64)
    n_ev = len(atrs)
    out, pnl, exit_ts, levs = simulate_futures_events_1s(
        ts,
        h,
        l,
        c,
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.float64),
        np.zeros(n_ev, dtype=np.int64),
        np.ones(n_ev, dtype=np.int8),
        atrs,
        np.full(n_ev, 1000, dtype=np.int64),
        params,
    )
    for i in range(6):
        assert out[i] == -1
        assert np.isnan(pnl[i])
        assert exit_ts[i] == -1
        assert levs[i] == 0.0

    expected_lev = 0.005 / 0.0015
    assert out[6] == OUTCOME_TP
    assert exit_ts[6] == 20_000
    assert levs[6] == pytest.approx(expected_lev)
    assert pnl[6] == pytest.approx(expected_lev * (0.0030 - 0.0007 - 0.0002))


def test_gap_slippage_past_sl_for_long_and_short_and_wick_recovery():
    ts, h, l, c = _flat_1s(300, 100.0)
    # Bar t=10s: Long gaps down through SL=99.80 to close=99.00 (-100 bps)
    h[10] = 99.50
    l[10] = 99.00
    c[10] = 99.00
    # Bar t=60s: Short gaps up through SL=100.20 to close=101.00 (-100 bps)
    h[60] = 101.00
    l[60] = 100.50
    c[60] = 101.00
    # Bar t=110s: Long wick hits SL=99.80 (low=99.70) then bounces to close=99.95 -> settles at -sl_pct (-20 bps)
    l[110] = 99.70
    c[110] = 99.95

    params = FuturesContractParams(
        k_tp=2.0,
        k_sl=1.0,
        horizon_sec=40,
        cost_entry=0.0007,
        cost_exit_tp=0.0007,
        cost_exit_sl=0.0007,
        cost_exit_timeout=0.0007,
        risk_per_trade=0.005,
        min_leverage=1.0,
        max_leverage=5.0,
    )
    out, pnl, exit_ts, levs = simulate_futures_events_1s(
        ts,
        h,
        l,
        c,
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.float64),
        np.array([0, 50_000, 100_000], dtype=np.int64),
        np.array([1, -1, 1], dtype=np.int8),
        np.array([0.002, 0.002, 0.002], dtype=np.float64),
        np.array([1000, 1000, 1000], dtype=np.int64),
        params,
    )

    assert list(out) == [OUTCOME_SL, OUTCOME_SL, OUTCOME_SL]
    assert list(exit_ts) == [10_000, 60_000, 110_000]
    np.testing.assert_allclose(levs, [2.5, 2.5, 2.5])

    # Gap slippage losses exceed -risk_per_trade (-0.005)
    assert pnl[0] == pytest.approx(2.5 * (-0.010 - 0.0014))
    assert pnl[0] < -params.risk_per_trade
    assert pnl[1] == pytest.approx(2.5 * (-0.010 - 0.0014))
    assert pnl[1] < -params.risk_per_trade
    # Wick bounce back above SL does NOT reduce SL loss below -sl_pct
    assert pnl[2] == pytest.approx(2.5 * (-0.002 - 0.0014))


def test_basis_stress_shifts_entry_and_barriers_symmetrically():
    # basis_stress = 10 bps (0.0010), ATR = 0.002 (sl=20bps, tp=40bps), lev = 2.5
    # Long:  p_entry = 100.10 -> sl_px = 99.8998, tp_px = 100.5004
    # Short: p_entry = 99.90  -> sl_px = 100.0998, tp_px = 99.5004
    params = FuturesContractParams(
        k_tp=2.0,
        k_sl=1.0,
        horizon_sec=50,
        cost_entry=0.0007,
        cost_exit_tp=0.0007,
        cost_exit_sl=0.0007,
        cost_exit_timeout=0.0007,
        risk_per_trade=0.005,
        min_leverage=1.0,
        max_leverage=5.0,
        basis_stress=0.001,
    )

    # 1) Unstressed TP (100.45 / 99.55) is NOT enough -> falls back to Timeout at 100.0
    ts_l, h_l, l_l, c_l = _flat_1s(100, 100.0)
    h_l[10] = 100.45
    ts_s, h_s, l_s, c_s = _flat_1s(100, 100.0)
    l_s[10] = 99.55

    ol, pnll, _, _ = simulate_futures_events_1s(
        ts_l,
        h_l,
        l_l,
        c_l,
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.float64),
        np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int8),
        np.array([0.002], dtype=np.float64),
        np.array([1000], dtype=np.int64),
        params,
    )
    os_, pnls, _, _ = simulate_futures_events_1s(
        ts_s,
        h_s,
        l_s,
        c_s,
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.float64),
        np.array([0], dtype=np.int64),
        np.array([-1], dtype=np.int8),
        np.array([0.002], dtype=np.float64),
        np.array([1000], dtype=np.int64),
        params,
    )
    assert ol[0] == OUTCOME_TIMEOUT and os_[0] == OUTCOME_TIMEOUT
    assert pnll[0] == pytest.approx(2.5 * ((100.0 / 100.10 - 1.0) - 0.0014))
    assert pnls[0] == pytest.approx(2.5 * (-(100.0 / 99.90 - 1.0) - 0.0014))

    # 2) Wick that only pierces stressed SL (99.89 / 100.11, wouldn't touch 99.80 / 100.20) hits SL
    l_l[20] = 99.89
    h_s[20] = 100.11
    ol2, pnll2, etl2, _ = simulate_futures_events_1s(
        ts_l,
        h_l,
        l_l,
        c_l,
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.float64),
        np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int8),
        np.array([0.002], dtype=np.float64),
        np.array([1000], dtype=np.int64),
        params,
    )
    os2, pnls2, ets2, _ = simulate_futures_events_1s(
        ts_s,
        h_s,
        l_s,
        c_s,
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.float64),
        np.array([0], dtype=np.int64),
        np.array([-1], dtype=np.int8),
        np.array([0.002], dtype=np.float64),
        np.array([1000], dtype=np.int64),
        params,
    )
    assert ol2[0] == OUTCOME_SL and os2[0] == OUTCOME_SL
    assert etl2[0] == 20_000 and ets2[0] == 20_000
    assert pnll2[0] == pytest.approx(2.5 * (-0.002 - 0.0014))
    assert pnls2[0] == pytest.approx(2.5 * (-0.002 - 0.0014))


def test_empty_arrays_out_of_range_and_horizon_gap_never_leaks_future_bar():
    empty_i64 = np.empty(0, dtype=np.int64)
    empty_f64 = np.empty(0, dtype=np.float64)
    params = FuturesContractParams(horizon_sec=100)

    # 1) Empty ts_1s with active events -> safely skipped
    out_e, pnl_e, et_e, lev_e = simulate_futures_events_1s(
        empty_i64,
        empty_f64,
        empty_f64,
        empty_f64,
        empty_i64,
        empty_f64,
        np.array([0, 10_000], dtype=np.int64),
        np.array([1, -1], dtype=np.int8),
        np.array([0.01, 0.01], dtype=np.float64),
        np.array([1000, 1000], dtype=np.int64),
        params,
    )
    assert list(out_e) == [-1, -1]
    assert np.all(np.isnan(pnl_e))
    assert list(et_e) == [-1, -1]
    np.testing.assert_array_equal(lev_e, [0.0, 0.0])

    # 2) Empty events with non-empty ts_1s -> empty outputs with exact dtypes
    ts, h, l, c = _flat_1s(10, 100.0)
    o0, p0, e0, l0 = simulate_futures_events_1s(
        ts,
        h,
        l,
        c,
        empty_i64,
        empty_f64,
        empty_i64,
        np.empty(0, dtype=np.int8),
        empty_f64,
        empty_i64,
        params,
    )
    assert o0.shape == (0,) and o0.dtype == np.int8
    assert p0.shape == (0,) and p0.dtype == np.float64
    assert e0.shape == (0,) and e0.dtype == np.int64
    assert l0.shape == (0,) and l0.dtype == np.float64

    # 3) Entry past end of ts_1s OR non-positive/NaN entry close -> safely skipped;
    #    Entry on very last bar (i_end == i0) resolves as Timeout at i0.
    c_bad = c.copy()
    c_bad[2] = np.nan
    c_bad[3] = 0.0
    o_edge, p_edge, e_edge, l_edge = simulate_futures_events_1s(
        ts,
        h,
        l,
        c_bad,
        empty_i64,
        empty_f64,
        np.array([2000, 3000, 9000, 20_000], dtype=np.int64),
        np.array([1, 1, 1, 1], dtype=np.int8),
        np.array([0.01, 0.01, 0.01, 0.01], dtype=np.float64),
        np.zeros(4, dtype=np.int64),
        params,
    )
    assert o_edge[0] == -1 and np.isnan(p_edge[0]) and e_edge[0] == -1 and l_edge[0] == 0.0
    assert o_edge[1] == -1 and np.isnan(p_edge[1]) and e_edge[1] == -1 and l_edge[1] == 0.0
    assert o_edge[2] == OUTCOME_TIMEOUT and e_edge[2] == 9000
    assert p_edge[2] == pytest.approx(-0.0014) and l_edge[2] == pytest.approx(1.0)
    assert o_edge[3] == -1 and np.isnan(p_edge[3]) and e_edge[3] == -1 and l_edge[3] == 0.0

    # 4) Horizon gap: ts jumps from 50_000 to 500_000; entry at 1_000 with horizon_sec=100 (end_ms=101_000)
    #    MUST settle at 50_000, NEVER leak future bar at 500_000!
    ts_gap = np.array([0, 1000, 50_000, 500_000], dtype=np.int64)
    h_gap = np.array([100.0, 100.0, 100.0, 105.0], dtype=np.float64)
    l_gap = np.array([100.0, 100.0, 100.0, 95.0], dtype=np.float64)
    c_gap = np.array([100.0, 100.0, 100.5, 105.0], dtype=np.float64)
    og, pg, eg, lg = simulate_futures_events_1s(
        ts_gap,
        h_gap,
        l_gap,
        c_gap,
        empty_i64,
        empty_f64,
        np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int8),
        np.array([0.01], dtype=np.float64),
        np.array([1000], dtype=np.int64),
        params,
    )
    assert og[0] == OUTCOME_TIMEOUT
    assert eg[0] == 50_000
    assert lg[0] == pytest.approx(1.0)
    assert pg[0] == pytest.approx(0.005 - 0.0014)


def test_futures_contract_and_input_validation():
    with pytest.raises(ValueError):
        FuturesContractParams(k_tp=0.0)
    with pytest.raises(ValueError):
        FuturesContractParams(k_tp=float("nan"))
    with pytest.raises(ValueError):
        FuturesContractParams(k_sl=-1.0)
    with pytest.raises(ValueError):
        FuturesContractParams(horizon_sec=0)
    with pytest.raises(ValueError):
        FuturesContractParams(cost_entry=-0.0001)
    with pytest.raises(ValueError):
        FuturesContractParams(cost_exit_tp=float("inf"))
    with pytest.raises(ValueError):
        FuturesContractParams(cost_exit_sl=-0.0001)
    with pytest.raises(ValueError):
        FuturesContractParams(cost_exit_timeout=-0.0001)
    with pytest.raises(ValueError):
        FuturesContractParams(risk_per_trade=-0.001)
    with pytest.raises(ValueError):
        FuturesContractParams(basis_stress=-0.001)
    with pytest.raises(ValueError):
        FuturesContractParams(min_leverage=0.0)
    with pytest.raises(ValueError):
        FuturesContractParams(min_leverage=3.0, max_leverage=2.0)
    with pytest.raises(ValueError):
        FuturesContractParams(min_leverage=float("nan"))

    ts, h, l, c = _flat_1s(10, 100.0)
    ft = np.array([1000, 2000], dtype=np.int64)
    fr = np.array([0.0001, 0.0001], dtype=np.float64)
    dec = np.array([0], dtype=np.int64)
    sides = np.array([1], dtype=np.int8)
    atrs = np.array([0.01], dtype=np.float64)
    delays = np.array([1000], dtype=np.int64)
    params = FuturesContractParams()

    # Non-monotonic ts_1s
    with pytest.raises(ValueError, match="monotonic"):
        simulate_futures_events_1s(
            np.array([1000, 0], dtype=np.int64),
            h[:2],
            l[:2],
            c[:2],
            ft,
            fr,
            dec,
            sides,
            atrs,
            delays,
            params,
        )

    # Non-monotonic fund_ts_ms
    with pytest.raises(ValueError, match="monotonic"):
        simulate_futures_events_1s(
            ts,
            h,
            l,
            c,
            np.array([2000, 1000], dtype=np.int64),
            fr,
            dec,
            sides,
            atrs,
            delays,
            params,
        )

    # Non-finite fund_rates
    with pytest.raises(ValueError, match="finite"):
        simulate_futures_events_1s(
            ts,
            h,
            l,
            c,
            ft,
            np.array([0.0001, np.nan], dtype=np.float64),
            dec,
            sides,
            atrs,
            delays,
            params,
        )

    # Mismatched market lengths
    with pytest.raises(ValueError, match="identical length"):
        simulate_futures_events_1s(ts, h[:-1], l, c, ft, fr, dec, sides, atrs, delays, params)

    # Mismatched funding lengths
    with pytest.raises(ValueError, match="identical length"):
        simulate_futures_events_1s(ts, h, l, c, ft, fr[:-1], dec, sides, atrs, delays, params)

    # Mismatched event lengths
    with pytest.raises(ValueError, match="identical length"):
        simulate_futures_events_1s(ts, h, l, c, ft, fr, dec, sides, np.array([0.01, 0.02]), delays, params)

    # Invalid 2D array
    with pytest.raises(ValueError, match="1-dimensional"):
        simulate_futures_events_1s(
            ts.reshape(1, -1),
            h.reshape(1, -1),
            l.reshape(1, -1),
            c.reshape(1, -1),
            ft,
            fr,
            dec,
            sides,
            atrs,
            delays,
            params,
        )

    # Invalid side (0)
    with pytest.raises(ValueError, match="sides"):
        simulate_futures_events_1s(
            ts,
            h,
            l,
            c,
            ft,
            fr,
            dec,
            np.array([0], dtype=np.int8),
            atrs,
            delays,
            params,
        )

    # Negative delay_entry_ms
    with pytest.raises(ValueError, match="non-negative"):
        simulate_futures_events_1s(
            ts,
            h,
            l,
            c,
            ft,
            fr,
            dec,
            sides,
            atrs,
            np.array([-1], dtype=np.int64),
            params,
        )


def test_non_unit_k_sl_scales_barriers_sizing_and_sub_fee_floor():
    ts, h, l, c = _flat_1s(120, 100.0)
    # Config B (k_tp=1.5, k_sl=1.5):
    # Event 0: atr=0.0009 -> sl_pct = 1.5 * 0.0009 = 0.00135 <= 0.0014 -> SKIP
    # Event 1: atr=0.0020 -> sl_pct = 0.0030, tp_pct = 0.0030, lev = 0.005 / 0.0030 = 5/3; TP at t=20s (100.35)
    # Event 2: atr=0.0020 (Short) -> hits SL at t=20s (100.35 >= 100.30, close=100.0)
    h[20] = 100.35

    params = FuturesContractParams(
        k_tp=1.5,
        k_sl=1.5,
        horizon_sec=50,
        cost_entry=0.0007,
        cost_exit_tp=0.0007,
        cost_exit_sl=0.0007,
        cost_exit_timeout=0.0007,
        risk_per_trade=0.005,
        min_leverage=1.0,
        max_leverage=5.0,
    )
    out, pnl, exit_ts, levs = simulate_futures_events_1s(
        ts,
        h,
        l,
        c,
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.float64),
        np.array([0, 0, 0], dtype=np.int64),
        np.array([1, 1, -1], dtype=np.int8),
        np.array([0.0009, 0.0020, 0.0020], dtype=np.float64),
        np.array([1000, 1000, 1000], dtype=np.int64),
        params,
    )
    assert out[0] == -1 and np.isnan(pnl[0]) and exit_ts[0] == -1 and levs[0] == 0.0

    expected_lev = 0.005 / 0.003
    assert out[1] == OUTCOME_TP and exit_ts[1] == 20_000
    assert levs[1] == pytest.approx(expected_lev)
    assert pnl[1] == pytest.approx(expected_lev * (0.003 - 0.0014))

    assert out[2] == OUTCOME_SL and exit_ts[2] == 20_000
    assert levs[2] == pytest.approx(expected_lev)
    assert pnl[2] == pytest.approx(expected_lev * (-0.003 - 0.0014))
