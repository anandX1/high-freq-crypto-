import numpy as np
import pytest

from moon_copilot.sim import (
    OUTCOME_BUST,
    OUTCOME_TARGET,
    OUTCOME_TIMEOUT,
    ContractParams,
    apply_india_tax_regime,
    simulate_events_1s,
)


def _flat_1s_path(n_sec: int = 200, base_price: float = 100.0):
    ts = np.arange(n_sec, dtype=np.int64) * 1000
    h = np.full(n_sec, base_price, dtype=np.float64)
    l = np.full(n_sec, base_price, dtype=np.float64)
    c = np.full(n_sec, base_price, dtype=np.float64)
    return ts, h, l, c


@pytest.mark.parametrize("side", [1, -1])
def test_bust_first_tie_same_second_candle_for_long_and_short(side: int):
    ts, h, l, c = _flat_1s_path(200, 100.0)
    # Leverage 50x => Bust is 2% adverse (98.0 long / 102.0 short), +200% Target is 4% favorable (104.0 long / 96.0 short).
    # Exact simultaneous touch on candle t=10s MUST resolve deterministically to Bust.
    if side == 1:
        h[10] = 104.0
        l[10] = 98.0
    else:
        h[10] = 102.0
        l[10] = 96.0

    outcomes, pnls, exit_ts = simulate_events_1s(
        ts,
        h,
        l,
        c,
        decision_ts_ms=np.array([0], dtype=np.int64),
        sides=np.array([side], dtype=np.int8),
        leverages=np.array([50], dtype=np.int32),
        delay_entry_ms=np.array([2000], dtype=np.int64),
        delay_exit_ms=np.array([0], dtype=np.int64),
        miss_flags=np.array([False]),
        params=ContractParams(target_g=2.0, horizon_sec=100, fee_inside=False, fee_perf=0.10),
    )
    assert outcomes[0] == OUTCOME_BUST
    assert pnls[0] == pytest.approx(-1.01)
    assert exit_ts[0] == 10_000


def test_long_and_short_symmetry_with_entry_exit_drag_and_basis_stress_inside_leverage():
    # Compare Long (+1) and Short (-1) under exact mirror price paths with d_entry=5bps, basis_stress=2bps, d_exit=3bps.
    # Total entry+basis adverse shift = 7 bps inside L*=50:
    #   Long:  p_entry = 100 * 1.0007 = 100.07 -> bust = 98.0686, tp = 104.0728
    #   Short: p_entry = 100 * 0.9993 = 99.93  -> bust = 101.9286, tp = 95.9328
    params = ContractParams(
        target_g=2.0,
        horizon_sec=100,
        fee_inside=False,
        fee_perf=0.10,
        d_entry=0.0005,
        d_exit=0.0003,
        basis_stress=0.0002,
    )

    # 1) Unstressed TP (+4% = 104.0 / 96.0) is NOT enough once stressed -> falls back to timeout
    ts_l, h_l, l_l, c_l = _flat_1s_path(200, 100.0)
    h_l[20] = 104.05  # < 104.0728
    ts_s, h_s, l_s, c_s = _flat_1s_path(200, 100.0)
    l_s[20] = 95.95  # > 95.9328

    o_l, pnl_l, _ = simulate_events_1s(
        ts_l, h_l, l_l, c_l,
        np.array([0], dtype=np.int64), np.array([1], dtype=np.int8), np.array([50], dtype=np.int32),
        np.array([2000], dtype=np.int64), np.array([0], dtype=np.int64), np.array([False]), params,
    )
    o_s, pnl_s, _ = simulate_events_1s(
        ts_s, h_s, l_s, c_s,
        np.array([0], dtype=np.int64), np.array([-1], dtype=np.int8), np.array([50], dtype=np.int32),
        np.array([2000], dtype=np.int64), np.array([0], dtype=np.int64), np.array([False]), params,
    )
    assert o_l[0] == OUTCOME_TIMEOUT
    assert o_s[0] == OUTCOME_TIMEOUT
    # Timeout at ref price 100.0 loses entry+basis+exit drag inside 50x
    expected_long_timeout = 50.0 * ((100.0 / 100.07 - 1.0) - 0.0003) - 0.01
    expected_short_timeout = 50.0 * (-(100.0 / 99.93 - 1.0) - 0.0003) - 0.01
    assert pnl_l[0] == pytest.approx(expected_long_timeout)
    assert pnl_s[0] == pytest.approx(expected_short_timeout)

    # 2) Wick that only breaches stressed bust (98.06 / 101.92, wouldn't breach 98.00 / 102.00) busts BOTH
    ts_lb, h_lb, l_lb, c_lb = _flat_1s_path(200, 100.0)
    l_lb[15] = 98.06
    ts_sb, h_sb, l_sb, c_sb = _flat_1s_path(200, 100.0)
    h_sb[15] = 101.94

    ob_l, pnl_bl, et_l = simulate_events_1s(
        ts_lb, h_lb, l_lb, c_lb,
        np.array([0], dtype=np.int64), np.array([1], dtype=np.int8), np.array([50], dtype=np.int32),
        np.array([2000], dtype=np.int64), np.array([0], dtype=np.int64), np.array([False]), params,
    )
    ob_s, pnl_bs, et_s = simulate_events_1s(
        ts_sb, h_sb, l_sb, c_sb,
        np.array([0], dtype=np.int64), np.array([-1], dtype=np.int8), np.array([50], dtype=np.int32),
        np.array([2000], dtype=np.int64), np.array([0], dtype=np.int64), np.array([False]), params,
    )
    assert ob_l[0] == OUTCOME_BUST and ob_s[0] == OUTCOME_BUST
    assert pnl_bl[0] == pytest.approx(-1.01) and pnl_bs[0] == pytest.approx(-1.01)
    assert et_l[0] == 15_000 and et_s[0] == 15_000

    # 3) Stressed TP hit -> exact identical net PnL with d_exit inside 50x: r_gross = 2.0 - 50*0.0003 = 1.985
    h_l[25] = 104.08
    l_s[25] = 95.92
    ot_l, pnlt_l, _ = simulate_events_1s(
        ts_l, h_l, l_l, c_l,
        np.array([0], dtype=np.int64), np.array([1], dtype=np.int8), np.array([50], dtype=np.int32),
        np.array([2000], dtype=np.int64), np.array([0], dtype=np.int64), np.array([False]), params,
    )
    ot_s, pnlt_s, _ = simulate_events_1s(
        ts_s, h_s, l_s, c_s,
        np.array([0], dtype=np.int64), np.array([-1], dtype=np.int8), np.array([50], dtype=np.int32),
        np.array([2000], dtype=np.int64), np.array([0], dtype=np.int64), np.array([False]), params,
    )
    expected_tp_pnl = 0.90 * (2.0 - 50.0 * 0.0003) - 0.01  # 1.7765
    assert ot_l[0] == OUTCOME_TARGET and ot_s[0] == OUTCOME_TARGET
    assert pnlt_l[0] == pytest.approx(expected_tp_pnl)
    assert pnlt_s[0] == pytest.approx(expected_tp_pnl)


@pytest.mark.parametrize(
    "fee_inside,fee_perf,d_exit,expected_target,expected_bust",
    [
        # Variant A (additive fee_open=0.01 on 1.00 active stake):
        (False, 0.10, 0.0, 1.79, -1.01),
        (False, 0.10, 0.0005, 0.90 * (2.0 - 50.0 * 0.0005) - 0.01, -1.01),  # 1.7675
        (False, 0.15, 0.0, 0.85 * 2.0 - 0.01, -1.01),  # 1.69
        (False, 0.20, 0.0, 0.80 * 2.0 - 0.01, -1.01),  # 1.59
        # Variant B (fee_open=0.01 deducted from stake -> 0.99 active stake):
        (True, 0.10, 0.0, 0.99 * (0.90 * 2.0) - 0.01, -1.00),  # 1.772
        (True, 0.10, 0.0005, 0.99 * (0.90 * (2.0 - 50.0 * 0.0005)) - 0.01, -1.00),  # 1.749725
        (True, 0.15, 0.0, 0.99 * (0.85 * 2.0) - 0.01, -1.00),  # 1.673
        (True, 0.20, 0.0, 0.99 * (0.80 * 2.0) - 0.01, -1.00),  # 1.574
    ],
)
def test_variant_a_vs_variant_b_exact_penny_math(
    fee_inside: bool,
    fee_perf: float,
    d_exit: float,
    expected_target: float,
    expected_bust: float,
):
    ts, h, l, c = _flat_1s_path(200, 100.0)
    h[20] = 104.1  # Event 0 hits Target at 50x
    l[120] = 97.9  # Event 1 (decided at 110s) hits Bust at 50x

    params = ContractParams(
        target_g=2.0,
        horizon_sec=50,
        fee_open=0.01,
        fee_perf=fee_perf,
        fee_inside=fee_inside,
        d_exit=d_exit,
    )
    outcomes, pnls, _ = simulate_events_1s(
        ts,
        h,
        l,
        c,
        decision_ts_ms=np.array([0, 110_000], dtype=np.int64),
        sides=np.array([1, 1], dtype=np.int8),
        leverages=np.array([50, 50], dtype=np.int32),
        delay_entry_ms=np.array([2000, 2000], dtype=np.int64),
        delay_exit_ms=np.array([0, 0], dtype=np.int64),
        miss_flags=np.array([False, False]),
        params=params,
    )
    assert outcomes[0] == OUTCOME_TARGET
    assert pnls[0] == pytest.approx(expected_target)
    assert outcomes[1] == OUTCOME_BUST
    assert pnls[1] == pytest.approx(expected_bust)


def test_manual_close_bust_during_delay_exit_ms_and_successful_manual_close():
    # 1) Hits +200% at t=20s, crashes to Bust at t=23s before 5s manual exit finishes at t=25s -> BUST
    ts, h, l, c = _flat_1s_path(200, 100.0)
    h[20] = 104.2
    l[23] = 97.5
    c[25] = 103.5

    params = ContractParams(target_g=2.0, horizon_sec=100, manual_close=True, fee_inside=False, fee_perf=0.10)
    outcomes, pnls, exit_ts = simulate_events_1s(
        ts,
        h,
        l,
        c,
        np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int8),
        np.array([50], dtype=np.int32),
        np.array([2000], dtype=np.int64),
        np.array([5000], dtype=np.int64),
        np.array([False]),
        params,
    )
    assert outcomes[0] == OUTCOME_BUST
    assert pnls[0] == pytest.approx(-1.01)
    assert exit_ts[0] == 23_000

    # 2) Same trigger, Bust occurs on the EXACT target_exit_ms second (t=25s) -> still BUST
    l[23] = 100.0
    l[25] = 97.9
    o_tie, pnl_tie, et_tie = simulate_events_1s(
        ts, h, l, c,
        np.array([0], dtype=np.int64), np.array([1], dtype=np.int8), np.array([50], dtype=np.int32),
        np.array([2000], dtype=np.int64), np.array([5000], dtype=np.int64), np.array([False]),
        params,
    )
    assert o_tie[0] == OUTCOME_BUST
    assert pnl_tie[0] == pytest.approx(-1.01)
    assert et_tie[0] == 25_000

    # 3) No Bust during delay_exit_ms -> settles at close_1s[25] (103.5 -> +3.5% * 50 = +175% gross)
    l[25] = 100.0
    params_exit = ContractParams(
        target_g=2.0, horizon_sec=100, manual_close=True, fee_inside=False, fee_perf=0.10, d_exit=0.0002
    )
    o_ok, pnl_ok, et_ok = simulate_events_1s(
        ts, h, l, c,
        np.array([0], dtype=np.int64), np.array([1], dtype=np.int8), np.array([50], dtype=np.int32),
        np.array([2000], dtype=np.int64), np.array([5000], dtype=np.int64), np.array([False]),
        params_exit,
    )
    expected_r_gross = 50.0 * ((103.5 / 100.0 - 1.0) - 0.0002)  # 1.74
    assert o_ok[0] == OUTCOME_TARGET
    assert pnl_ok[0] == pytest.approx(0.90 * expected_r_gross - 0.01)
    assert et_ok[0] == 25_000

    # 4) Short side manual close: triggers +200% at t=20s (95.8), settles at t=25s (96.5) OR busts at t=23s (102.5)
    ts_s, h_s, l_s, c_s = _flat_1s_path(200, 100.0)
    l_s[20] = 95.8
    c_s[25] = 96.5
    os_ok, pnls_ok, ets_ok = simulate_events_1s(
        ts_s, h_s, l_s, c_s,
        np.array([0], dtype=np.int64), np.array([-1], dtype=np.int8), np.array([50], dtype=np.int32),
        np.array([2000], dtype=np.int64), np.array([5000], dtype=np.int64), np.array([False]),
        params_exit,
    )
    assert os_ok[0] == OUTCOME_TARGET
    assert pnls_ok[0] == pytest.approx(0.90 * expected_r_gross - 0.01)
    assert ets_ok[0] == 25_000

    h_s[23] = 102.5
    os_bust, pnls_bust, ets_bust = simulate_events_1s(
        ts_s, h_s, l_s, c_s,
        np.array([0], dtype=np.int64), np.array([-1], dtype=np.int8), np.array([50], dtype=np.int32),
        np.array([2000], dtype=np.int64), np.array([5000], dtype=np.int64), np.array([False]),
        params_exit,
    )
    assert os_bust[0] == OUTCOME_BUST
    assert pnls_bust[0] == pytest.approx(-1.01)
    assert ets_bust[0] == 23_000

    # 5) Manual close with delay_exit_ms=0 settles immediately on trigger bar close,
    #    and trigger near horizon end (target_exit_ms > end_ms) resolves as Timeout at i_end
    ts_m, h_m, l_m, c_m = _flat_1s_path(200, 100.0)
    h_m[10] = 104.2
    c_m[10] = 104.1
    h_m[199] = 104.2
    c_m[199] = 103.0  # Event 1 enters at 102s, end_ms=199s? Use horizon=97s -> i_end=199; trigger at 198s w/ 5s delay -> Timeout
    h_m[198] = 104.2
    om, pnlm, etm = simulate_events_1s(
        ts_m, h_m, l_m, c_m,
        np.array([0, 100_000], dtype=np.int64),
        np.array([1, 1], dtype=np.int8),
        np.array([50, 50], dtype=np.int32),
        np.array([2000, 2000], dtype=np.int64),
        np.array([0, 5000], dtype=np.int64),
        np.array([False, False]),
        ContractParams(target_g=2.0, horizon_sec=97, manual_close=True, fee_inside=False, fee_perf=0.10),
    )
    assert om[0] == OUTCOME_TARGET
    assert pnlm[0] == pytest.approx(0.90 * (50.0 * 0.041) - 0.01)
    assert etm[0] == 10_000
    assert om[1] == OUTCOME_TIMEOUT
    assert pnlm[1] == pytest.approx(0.90 * (50.0 * 0.030) - 0.01)
    assert etm[1] == 199_000


def test_manual_close_miss_flags_holds_onward_to_bust_or_timeout():
    ts, h, l, c = _flat_1s_path(300, 100.0)
    # Event 0 (t=0, enter t=2, end t=102): touches +200% at t=20s, missed -> holds onward and Busts at t=50s
    h[20] = 104.5
    l[50] = 97.5

    # Event 1 (t=120s, enter t=122, end t=222): touches +200% at t=140s, missed -> never busts, expires Timeout at t=222s (+1%)
    h[140] = 104.5
    c[222] = 101.0

    params_manual = ContractParams(
        target_g=2.0, horizon_sec=100, manual_close=True, p_miss=0.05, fee_inside=False, fee_perf=0.10
    )
    outcomes, pnls, exit_ts = simulate_events_1s(
        ts,
        h,
        l,
        c,
        decision_ts_ms=np.array([0, 120_000], dtype=np.int64),
        sides=np.array([1, 1], dtype=np.int8),
        leverages=np.array([50, 50], dtype=np.int32),
        delay_entry_ms=np.array([2000, 2000], dtype=np.int64),
        delay_exit_ms=np.array([0, 0], dtype=np.int64),
        miss_flags=np.array([True, True]),
        params=params_manual,
    )
    assert outcomes[0] == OUTCOME_BUST
    assert pnls[0] == pytest.approx(-1.01)
    assert exit_ts[0] == 50_000

    assert outcomes[1] == OUTCOME_TIMEOUT
    assert pnls[1] == pytest.approx(0.90 * 0.50 - 0.01)
    assert exit_ts[1] == 222_000

    # Auto-TP must ignore miss_flags=True and exit immediately at +G
    params_auto = ContractParams(target_g=2.0, horizon_sec=100, manual_close=False, fee_inside=False, fee_perf=0.10)
    o_auto, pnl_auto, et_auto = simulate_events_1s(
        ts,
        h,
        l,
        c,
        decision_ts_ms=np.array([0], dtype=np.int64),
        sides=np.array([1], dtype=np.int8),
        leverages=np.array([50], dtype=np.int32),
        delay_entry_ms=np.array([2000], dtype=np.int64),
        delay_exit_ms=np.array([0], dtype=np.int64),
        miss_flags=np.array([True]),
        params=params_auto,
    )
    assert o_auto[0] == OUTCOME_TARGET
    assert pnl_auto[0] == pytest.approx(1.79)
    assert et_auto[0] == 20_000


def test_time_truncated_positive_and_negative_pnl_capped_at_minus_one():
    ts, h, l, c = _flat_1s_path(400, 100.0)
    # Event 0 (enter t=2, end t=102): positive timeout +1% -> +50% gross
    c[102] = 101.0
    # Event 1 (enter t=122, end t=222): negative timeout -0.5% -> -25% gross (no bust)
    c[222] = 99.5
    # Event 2 (enter t=242, end t=342): close -1.95% (low stays at 98.05 > bust 98.00) AND d_exit=0.002 ->
    # raw r_gross = 50 * (-0.0195 - 0.002) = -1.075 < -1.00 -> MUST cap gross loss at -1.00!
    l[342] = 98.05
    c[342] = 98.05

    for fee_inside, bust_floor in ((False, -1.01), (True, -1.00)):
        scale = 0.99 if fee_inside else 1.0
        params = ContractParams(
            target_g=2.0,
            horizon_sec=100,
            fee_open=0.01,
            fee_perf=0.10,
            fee_inside=fee_inside,
            d_exit=0.002,
        )
        outcomes, pnls, exit_ts = simulate_events_1s(
            ts,
            h,
            l,
            c,
            decision_ts_ms=np.array([0, 120_000, 240_000], dtype=np.int64),
            sides=np.array([1, 1, 1], dtype=np.int8),
            leverages=np.array([50, 50, 50], dtype=np.int32),
            delay_entry_ms=np.array([2000, 2000, 2000], dtype=np.int64),
            delay_exit_ms=np.array([0, 0, 0], dtype=np.int64),
            miss_flags=np.array([False, False, False]),
            params=params,
        )
        assert list(outcomes) == [OUTCOME_TIMEOUT, OUTCOME_TIMEOUT, OUTCOME_TIMEOUT]
        assert list(exit_ts) == [102_000, 222_000, 342_000]

        # Event 0: r_gross = 50 * (0.01 - 0.002) = 0.40
        assert pnls[0] == pytest.approx(scale * 0.90 * 0.40 - 0.01)
        # Event 1: r_gross = 50 * (-0.005 - 0.002) = -0.35 (no fee_perf on losses)
        assert pnls[1] == pytest.approx(scale * (-0.35) - 0.01)
        # Event 2: r_gross capped at -1.00 -> net = -1.01 (Var A) / -1.00 (Var B)
        assert pnls[2] == pytest.approx(bust_floor)


def test_leverage_zero_no_trade_skip_and_out_of_range_entry():
    ts, h, l, c = _flat_1s_path(200, 100.0)
    h[20] = 104.5

    outcomes, pnls, exit_ts = simulate_events_1s(
        ts,
        h,
        l,
        c,
        decision_ts_ms=np.array([0, 0, 500_000], dtype=np.int64),
        sides=np.array([1, 1, -1], dtype=np.int8),
        leverages=np.array([50, 0, 50], dtype=np.int32),
        delay_entry_ms=np.array([2000, 2000, 2000], dtype=np.int64),
        delay_exit_ms=np.array([0, 0, 0], dtype=np.int64),
        miss_flags=np.array([False, False, False]),
        params=ContractParams(target_g=2.0, horizon_sec=100),
    )
    assert outcomes[0] == OUTCOME_TARGET
    assert pnls[0] == pytest.approx(1.79)
    assert exit_ts[0] == 20_000

    # Index 1 (L*=0 NO-TRADE) and Index 2 (entry past end of ts_1s) safely skipped
    assert outcomes[1] == -1 and outcomes[2] == -1
    assert np.isnan(pnls[1]) and np.isnan(pnls[2])
    assert exit_ts[1] == -1 and exit_ts[2] == -1


def test_empty_ts_1s_and_empty_events_safety_and_horizon_gap_never_leaks_future_bar():
    empty_i64 = np.empty(0, dtype=np.int64)
    empty_f64 = np.empty(0, dtype=np.float64)

    # Empty ts_1s with active events -> all safely skipped, no crash
    outcomes, pnls, exit_ts = simulate_events_1s(
        empty_i64,
        empty_f64,
        empty_f64,
        empty_f64,
        decision_ts_ms=np.array([0, 10_000], dtype=np.int64),
        sides=np.array([1, -1], dtype=np.int8),
        leverages=np.array([50, 25], dtype=np.int32),
        delay_entry_ms=np.array([2000, 2000], dtype=np.int64),
        delay_exit_ms=np.array([0, 0], dtype=np.int64),
        miss_flags=np.array([False, False]),
        params=ContractParams(),
    )
    assert list(outcomes) == [-1, -1]
    assert np.all(np.isnan(pnls))
    assert list(exit_ts) == [-1, -1]

    # Empty events with non-empty ts_1s -> empty outputs with exact dtypes
    ts, h, l, c = _flat_1s_path(10, 100.0)
    o0, p0, e0 = simulate_events_1s(
        ts,
        h,
        l,
        c,
        empty_i64,
        np.empty(0, dtype=np.int8),
        np.empty(0, dtype=np.int32),
        empty_i64,
        empty_i64,
        np.empty(0, dtype=np.bool_),
        ContractParams(),
    )
    assert o0.shape == (0,) and o0.dtype == np.int8
    assert p0.shape == (0,) and p0.dtype == np.float64
    assert e0.shape == (0,) and e0.dtype == np.int64

    # Gap at horizon boundary: ts jumps from 50_000 to 500_000; horizon_sec=100 from entry t=2_000 (end_ms=102_000)
    # Must settle at last bar <= 102_000 (t=50_000), NEVER inspect future bar at t=500_000!
    ts_gap = np.array([0, 1000, 2000, 50_000, 500_000], dtype=np.int64)
    h_gap = np.array([100.0, 100.0, 100.0, 100.0, 105.0], dtype=np.float64)
    l_gap = np.array([100.0, 100.0, 100.0, 100.0, 95.0], dtype=np.float64)
    c_gap = np.array([100.0, 100.0, 100.0, 101.0, 105.0], dtype=np.float64)
    og, pnlg, etg = simulate_events_1s(
        ts_gap,
        h_gap,
        l_gap,
        c_gap,
        np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int8),
        np.array([50], dtype=np.int32),
        np.array([2000], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.array([False]),
        ContractParams(target_g=2.0, horizon_sec=100),
    )
    assert og[0] == OUTCOME_TIMEOUT
    assert pnlg[0] == pytest.approx(0.90 * 0.50 - 0.01)
    assert etg[0] == 50_000


def test_all_three_india_tax_regimes():
    pos_portfolio = np.array([1.79, -1.01, np.nan])
    neg_portfolio = np.array([0.50, -1.01, np.nan])
    zero_portfolio = np.array([1.01, -1.01])

    # 1) "zero": untouched copy, preserves NaNs and does not alias input
    out_zero = apply_india_tax_regime(pos_portfolio, "zero")
    np.testing.assert_allclose(out_zero, pos_portfolio, equal_nan=True)
    assert out_zero is not pos_portfolio

    # 2) "net_30": 30% tax on net positive portfolio winnings only; no tax if sum <= 0
    out_net_pos = apply_india_tax_regime(pos_portfolio, "net_30")
    assert np.nansum(out_net_pos) == pytest.approx(0.70 * np.nansum(pos_portfolio))
    assert np.isnan(out_net_pos[2])

    out_net_neg = apply_india_tax_regime(neg_portfolio, "net_30")
    np.testing.assert_allclose(out_net_neg, neg_portfolio, equal_nan=True)

    out_net_zero = apply_india_tax_regime(zero_portfolio, "net_30")
    np.testing.assert_allclose(out_net_zero, zero_portfolio)

    # 3) "gross_30_no_offset": 30% per winning trade with zero loss offset
    out_gross = apply_india_tax_regime(pos_portfolio, "gross_30_no_offset")
    assert out_gross[0] == pytest.approx(1.79 * 0.70)
    assert out_gross[1] == pytest.approx(-1.01)
    assert np.isnan(out_gross[2])

    # Verify spec +200% breakeven win rate (~44.6%) under gross_30_no_offset
    post_win = apply_india_tax_regime(np.array([1.79, -1.01]), "gross_30_no_offset")
    breakeven = (-post_win[1]) / (post_win[0] - post_win[1])
    assert breakeven == pytest.approx(0.44631, abs=1e-4)

    with pytest.raises(ValueError, match="Unknown tax regime"):
        apply_india_tax_regime(pos_portfolio, "invalid_regime")


def test_contract_validation_rejects_invalid_inputs():
    ts, h, l, c = _flat_1s_path(20, 100.0)
    with pytest.raises(ValueError):
        ContractParams(target_g=0.0)
    with pytest.raises(ValueError):
        ContractParams(horizon_sec=0)
    with pytest.raises(ValueError):
        ContractParams(fee_open=1.0)
    with pytest.raises(ValueError):
        ContractParams(fee_perf=-0.01)
    with pytest.raises(ValueError):
        simulate_events_1s(
            ts,
            h,
            l,
            c,
            np.array([0], dtype=np.int64),
            np.array([0], dtype=np.int8),  # invalid side
            np.array([50], dtype=np.int32),
            np.array([1000], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([False]),
            ContractParams(),
        )
    with pytest.raises(ValueError, match="identical length"):
        simulate_events_1s(
            ts,
            h[:-1],
            l,
            c,
            np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int8),
            np.array([50], dtype=np.int32),
            np.array([1000], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([False]),
            ContractParams(),
        )
    with pytest.raises(ValueError, match="sorted"):
        simulate_events_1s(
            np.array([1000, 0], dtype=np.int64),
            h[:2],
            l[:2],
            c[:2],
            np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int8),
            np.array([50], dtype=np.int32),
            np.array([0], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([False]),
            ContractParams(),
        )
    with pytest.raises(ValueError, match="non-negative"):
        simulate_events_1s(
            ts,
            h,
            l,
            c,
            np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int8),
            np.array([50], dtype=np.int32),
            np.array([-100], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([False]),
            ContractParams(),
        )
