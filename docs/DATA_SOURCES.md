# Data sources and boundaries

| Input | Source and use |
| --- | --- |
| Primary spot gold | Refinitiv Workspace XAU= indicative BID history, in USD. It is not an executable historical fill or the LBMA PM benchmark. Raw observations are omitted. |
| Gold option volatility | Refinitiv at the money three and six month gold option volatility, including XAU3MO=R and XAU6MO=R as recorded in source receipts. Raw quotes are omitted. |
| GVZ | Cboe Gold ETF Volatility Index, thirty day implied volatility from gold ETF options. Provider terms continue to apply. Raw observations are omitted. |
| Treasury and policy rates | Federal Reserve H.15 / FRED series for three month Treasury, two year Treasury and effective federal funds rates. Rate formation uses the specified lag. |
| Inflation | US Bureau of Labor Statistics CUUR0000SA0, not seasonally adjusted, with archived publication dates from the BLS CPI news release index. |
| Monetary gold reserves | IMF IFS M.W0.RAFAGOLDV_OZT via DBnomics, physical world aggregate in millions of fine troy ounces. This is not COFER and is not identical to WGC purchase estimates. |
| Cash and equity benchmarks | Kenneth French Research Data Factors. Realised RF is used in return accounting and the regression target. |
| GLD and Treasury ETF validation | Adjusted public price histories and documented provider snapshots, retained as secondary exports. |

The three month reserve lag is an assumption, not a complete archive of historical first release dates. Current values may incorporate information unavailable in the original month. The same distinction between release dates and vintage values applies to CPI corrections. Snapshot hashes record what was actually used.

The public package contains aggregate result files, figures, source code, protocols and source receipts. It deliberately excludes raw observations, individual dated forecasts, daily return and position paths, transaction ledgers, private acquisition infrastructure and access credentials. The published charts are research illustrations, not downloadable price feeds.

The 16% reference budget was informed by the World Gold Council's March 2021 commentary, which discussed historical gold volatility over 2000 to 2020. It was not optimised from Table 4.

Sources: [Federal Reserve H.15](https://www.federalreserve.gov/releases/h15/), [BLS CPI archive](https://www.bls.gov/bls/news-release/cpi.htm), [IMF data](https://data.imf.org/), [Kenneth French library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), [World Gold Council commentary](https://www.gold.org/goldhub/research/gold-market-commentary-march-2021).
