# Phase 2a Perpetual Futures Pilot Report (BTCUSDT 30m ATR Triple-Barrier)

- **Verdict:** `KILL_1M_FEATURES_NEED_ORDERBOOK`
- **CUSUM Events:** `8448` (`mean spacing = 46.5 min`, `basis stress p95 = 6.76 bps`)
- **DSR / PBO (across scenarios):** `DSR (Config A) = 0.000`, `DSR (Config B) = 0.000`, `DSR (Best Primary) = 0.000`, `PBO = 0.748`
- **Config A (`cfgA_2to1_taker_14bps_1s`):** `Active = 930`, `% NO-TRADE = 88.99%`, `Med Lev = 2.79x`, `N_eff = 925.5`, `BSS = -0.0246`, `Realized EV = 0.00088`, `Boot p05 EV = -0.00107`, `Unfiltered EV = -0.00357`, `DSR = 0.000`
- **Config B (`cfgB_1to1_taker_14bps_1s`):** `Active = 2270`, `% NO-TRADE = 73.13%`, `Med Lev = 2.56x`, `N_eff = 2260.9`, `BSS = -0.0053`, `Realized EV = 0.00540`, `Boot p05 EV = nan`, `Unfiltered EV = -0.00332`, `DSR = 0.000`

| Scenario | Active | % NO-TRADE | N_eff | Med Lev | Taken | BSS | TP Recall | Realized EV | Boot p05 EV | Unfiltered EV | DSR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cfgA_2to1_maker_8bps_1s` | 2861 | 66.13% | 2854.9 | 4.24x | 123 | -0.0041 | 0.016 | 0.00015 | -0.00100 | -0.00245 | 0.000 |
| `cfgA_2to1_taker_14bps_1s` | 930 | 88.99% | 925.5 | 2.79x | 8 | -0.0246 | 0.053 | 0.00088 | -0.00107 | -0.00357 | 0.000 |
| `cfgA_2to1_taker_14bps_2s` | 930 | 88.99% | 925.6 | 2.79x | 7 | -0.0296 | 0.034 | -0.00034 | -0.00231 | -0.00352 | 0.000 |
| `cfgA_2to1_stress_20bps_1s` | 337 | 96.01% | 334.9 | 2.09x | 24 | -0.0446 | 0.070 | -0.00301 | -0.00381 | -0.00423 | 0.000 |
| `cfgA_2to1_taker_14bps_basis_stress` | 930 | 88.99% | 926.4 | 2.79x | 0 | -0.0125 | 0.000 | nan | nan | -0.00514 | 0.000 |
| `cfgB_1to1_maker_8bps_1s` | 4685 | 44.54% | 4671.7 | 3.65x | 6 | -0.0005 | 0.496 | -0.00144 | -0.00282 | -0.00224 | 0.000 |
| `cfgB_1to1_taker_14bps_1s` | 2270 | 73.13% | 2260.9 | 2.56x | 2 | -0.0053 | 0.729 | 0.00540 | nan | -0.00332 | 0.000 |
| `cfgB_1to1_taker_14bps_2s` | 2270 | 73.13% | 2262.4 | 2.56x | 0 | -0.0022 | 0.677 | nan | nan | -0.00334 | 0.000 |
| `cfgA_2to1_taker_14bps_1s_compressed` | 18 | 99.08% | 18.0 | 2.74x | 0 | nan | 0.000 | nan | nan | -0.00406 | 0.000 |
