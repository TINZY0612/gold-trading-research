# Gold Trading Strategies

Historical performance and predictive evidence from five gold signals.

**[Read the three page paper](reports/Gold_Trading_Strategies.pdf)** · **[Detailed results](docs/RESULTS.md)** · **[Methods](docs/METHODOLOGY.md)** · **[Result file index](docs/RESULTS_INDEX.md)**

Tin Zi Yik · The Chinese University of Hong Kong · November 2026

## Main finding

From March 2004 to October 2025, a rule combining momentum, US monetary policy and volatility sizing has Sharpe of **0.752**, compared with **0.627** for gold buy and hold. Maximum drawdown falls from **44.6% to 17.1%**, while compound annual return falls from **11.2% to 8.3%**. These are simulated historical results after the stated trading costs, with custody fees excluded.

The estimated Sharpe advantage is 0.125. Its nominal 95% paired block bootstrap interval, **-0.126 to 0.348**, includes zero and does not account for earlier strategy selection. Higher historical Sharpe does not establish a reliable future advantage.

![Gold wealth and drawdown](figures/paper/figure_3.png)

## What is tested

The study covers momentum, historical volatility, US policy expectations, reported official gold reserves and inflation. It compares individual forecasts, simple score rules, combined forecasts and short extensions. Further tests cover monitoring frequency, risk budgets, costs, subperiods, implied volatility, forecast horizons, alpha, dependence, equivalence and structural breaks.

The paper uses Refinitiv spot gold. Detailed exports also retain the earlier GLD validation and long spot samples so the research record remains complete. Their original sample and role labels are preserved. The GLD results are not part of the concise paper.

## Read and reproduce

- [Paper and figures](reports/Gold_Trading_Strategies.pdf)
- [Results explained, including raw and adjusted p values](docs/RESULTS.md)
- [Every aggregate result file and its columns](docs/RESULTS_INDEX.md)
- [Signal definitions, trading assumptions and inference](docs/METHODOLOGY.md)
- [Reproduction and data acquisition](docs/REPRODUCTION.md)
- [Data sources and distribution scope](docs/DATA_SOURCES.md)
- [Proposed live dashboard](docs/LIVE_DASHBOARD.md), a design document, not a running signal service

Analysis code and aggregate exports are under [research/gold_002](research/gold_002). Two earlier modules under research/gold_001 provide the existing portfolio accounting routines. Raw licensed observations, individual forecasts, daily ledgers, trades and credentials are excluded.

Check the published package without downloading market data:

```bash
python tools/verify_release.py
```

Full empirical reproduction requires the documented data snapshots and relevant vendor access. Downloading current revisions will not necessarily reproduce frozen historical values. See [reproduction](docs/REPRODUCTION.md).

## Interpretation and authorship

This is retrospective research. Chronological model training and delayed execution do not create an untouched discovery sample. Reserve reporting delays are assumed, historical vintages are incomplete, and the data do not measure all central bank demand. See the methods and source notes for the exact limits.

AI assisted the research, implementation and editing. The author reviewed the interpretation and takes responsibility for the published note. The repository preserves weak and inconclusive results alongside favourable historical comparisons.

No open source licence has been selected. See [licensing](LICENSING.md). This repository publishes research, not an automated order execution service.
