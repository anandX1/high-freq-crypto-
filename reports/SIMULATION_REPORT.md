# Simulation Showcase & Trade Trace Report

Generated directly from real historical market data (`BTCUSDT`, `2025-12` to `2026-08`, `8,448` horizon-scaled CUSUM triggers, mean spacing `46.5 min`, basis stress p95 `6.76 bps`, holdout `2026-09`–`2026-11` locked).

![Empirical Simulation Results](simulation_results.png)

## Empirical Simulation Comparison (Unfiltered CUSUM Events)

| Model / Venue Contract | Active Trades | Bust / SL (%) | Timeout (%) | Target / TP (%) | Mean PnL / Trade (%) | Bootstrap p05 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Moon.com Barrier (`Manual, 1% + 10% fees, p95=6s`) | 8,448 | 1.1% | 98.8% | 0.1% | -11.115% | -11.510% |
| Futures 2:1 ATR (`Taker 14 bps, 0.5% risk`) | 930 | 62.6% | 3.2% | 34.2% | -0.357% | -0.397% |
| Futures 1:1 ATR (`Taker 14 bps, 0.5% risk`) | 2,270 | 46.1% | 2.1% | 51.8% | -0.332% | -0.352% |
| Futures 1:1 ATR (`Maker 8 bps, 0.5% risk`) | 4,685 | 48.7% | 1.4% | 49.9% | -0.224% | -0.239% |

## Sample Real Simulated Trades (First 15 Active Futures Maker Trades)

Full `100`-row sample CSV: [simulation_trades_sample.csv](simulation_trades_sample.csv)

| Decision UTC | Side | Ref BTC | 15m ATR (bps) | Moon L* | Moon Out | Moon PnL | Fut 8bps Lev | Fut 8bps Out | Fut 8bps Eq PnL |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: |
| 2025-12-02 00:53:00 | LONG | 86647.05 | 7.41 | 72x | TIMEOUT | -0.0673 | 4.50x | SL | -0.00860 |
| 2025-12-02 01:14:00 | SHORT | 86742.02 | 16.70 | 63x | TIMEOUT | +0.0484 | 2.00x | TP | +0.00420 |
| 2025-12-02 02:07:00 | SHORT | 86356.00 | 7.44 | 72x | TIMEOUT | -0.5256 | 4.48x | SL | -0.00873 |
| 2025-12-02 02:19:00 | LONG | 86825.98 | 10.02 | 72x | TIMEOUT | -0.1742 | 3.33x | SL | -0.00780 |
| 2025-12-02 03:22:00 | SHORT | 86378.01 | 5.43 | 74x | TIMEOUT | -0.4602 | 5.00x | TP | +0.00207 |
| 2025-12-02 03:44:00 | LONG | 86785.05 | 8.95 | 74x | TIMEOUT | +0.1638 | 3.73x | TP | +0.00351 |
| 2025-12-02 04:19:00 | LONG | 87248.83 | 7.26 | 73x | TIMEOUT | -0.3289 | 4.59x | SL | -0.00871 |
| 2025-12-02 08:13:00 | SHORT | 86689.61 | 5.54 | 75x | TIMEOUT | +0.0112 | 5.00x | SL | -0.00820 |
| 2025-12-02 09:25:00 | LONG | 86889.91 | 7.39 | 75x | TIMEOUT | -0.2706 | 4.51x | SL | -0.00881 |
| 2025-12-02 11:12:00 | SHORT | 87058.31 | 8.55 | 74x | TIMEOUT | -0.3988 | 3.90x | SL | -0.00821 |
| 2025-12-02 13:04:00 | SHORT | 87126.21 | 6.90 | 77x | TIMEOUT | -0.2863 | 4.83x | SL | -0.00893 |
| 2025-12-02 13:37:00 | LONG | 87550.00 | 7.27 | 78x | TIMEOUT | +0.2062 | 4.58x | SL | -0.00876 |
| 2025-12-02 14:08:00 | LONG | 87981.36 | 11.98 | 78x | TIMEOUT | +0.4933 | 2.78x | TP | +0.00389 |
| 2025-12-02 14:46:00 | LONG | 88927.43 | 19.21 | 59x | TIMEOUT | +0.9774 | 1.73x | TP | +0.00431 |
| 2025-12-02 15:28:00 | SHORT | 90219.83 | 20.73 | 38x | TIMEOUT | -0.2920 | 1.61x | TP | +0.00436 |
