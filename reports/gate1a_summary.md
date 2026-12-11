# Gate 1a Pilot Report (BTCUSDT 30m +200% k=3.0)

- **Verdict:** `KILL_OR_PIVOT_EXCHANGE`
- **CUSUM Events:** `8448` active (`L* > 0`) out of `8448` triggers (`% NO-TRADE = 0.00%`, `mean spacing = 46.5 min`, `median L* = 99x`)
- **Basis Stress p95 (Spot vs Futures 1m):** `6.76 bps`
- **DSR / PBO (across scenarios):** `DSR = 0.000`, `PBO = 1.000`
- **Worst-Case Baseline (Auto-TP & Manual-Close, Variants A/B, f_perf=10%, p95=6s):** `N_eff = 7315.0`, `BSS = -0.0034`, `Target Recall = 0.000`, `Realized EV = nan` (vs RW `-0.0767`), `Boot p05 EV = nan`

## Leverage & % NO-TRADE Sensitivity (CUSUM Triggers)

| Volatility Estimator | Total Triggers | Active (`L* > 0`) | NO-TRADE (`L* == 0`) | % NO-TRADE | Median `L*` (Active) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `sigma_short` | 8448 | 8448 | 0 | 0.00% | 100x |
| `sigma_24h` | 8448 | 8448 | 0 | 0.00% | 100x |
| `sigma_safe` | 8448 | 8448 | 0 | 0.00% | 99x |

## Stress Scenario & India Tax Matrix

| Scenario | N_eff | Taken | BSS | Target Recall | Realized EV | Boot p05 EV | Unfiltered Tax EV (0% / net30 / gross30) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `auto_tp_varA_f10_p95` | 7315.0 | 1 | -0.0034 | 0.000 | -0.0193 | nan | -0.1111 / -0.1111 / -0.1272 |
| `auto_tp_varB_f10_p95` | 7315.0 | 1 | -0.0034 | 0.000 | -0.0192 | nan | -0.1101 / -0.1101 / -0.1260 |
| `manual_varA_f10_p95` | 7315.0 | 0 | -0.0033 | 0.000 | nan | nan | -0.1112 / -0.1112 / -0.1272 |
| `manual_varB_f10_p95` | 7315.0 | 0 | -0.0033 | 0.000 | nan | nan | -0.1101 / -0.1101 / -0.1260 |
| `manual_varB_f15_p95` | 7315.0 | 0 | -0.0033 | 0.000 | nan | nan | -0.1132 / -0.1132 / -0.1282 |
| `manual_varA_f20_10s` | 7315.5 | 0 | -0.0032 | 0.000 | nan | nan | -0.1335 / -0.1335 / -0.1466 |
| `manual_varA_f10_p95_compressed` | 1932.7 | 0 | -0.0168 | 0.000 | nan | nan | -0.1136 / -0.1136 / -0.1239 |
