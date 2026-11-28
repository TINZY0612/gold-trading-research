# Proposed live gold dashboard

Status: design only. This release does not deploy a live feed, publish a current trade recommendation or submit orders.

## What the page should show

The primary output is a target percentage of wealth in gold and Treasury bills. A buy/hold label without knowing the investor's existing position is ambiguous. An optional current allocation input can translate the target into increase, reduce or maintain exposure. Any no-trade band would be a new execution choice requiring its own validation.

Show separate cards for six month momentum, twelve month momentum, the twenty session policy spread and annualised volatility. Official reserves and inflation belong in a secondary research panel. They are not added to the selected M, P and V score by simply counting green lights.

The main decision is the frozen monthly strategy signal. Daily calculations can appear as a clearly marked next-rebalance preview. A changing quote is not permission to turn a monthly strategy into an intraday strategy. Gold price display and strategy update timestamps should be separate.

## Data and timing

| Input | Proposed refresh | Treatment |
| --- | --- | --- |
| Gold price | Latest completed daily bar, optional licensed delayed quote | Match the research instrument, currency and bar cutoff. A new provider or ETF proxy creates a separately validated version. |
| Momentum | Daily preview, official month end | Six and twelve calendar month excess returns using the same prior three month Treasury carry convention. |
| Historical EWMA volatility | Daily completed bars | Preserve the centre of mass, minimum history and annualisation. Use unlogged volatility for sizing. |
| Policy | When new daily Treasury and effective funds observations arrive | Preserve the one business day cutoff and twenty Treasury session smoothing. |
| Inflation | On the actual BLS release date | Keep release time, reference month and retrieved vintage distinct. |
| Official reserves | When a new report is available | Preserve the assumed three reference month lag, record revisions and do not label holdings changes as purchases. |
| Optional GVZ / option tenors | As licensed daily observations arrive | Keep these as sensitivity variants. Option tenor does not change the monthly decision frequency. |

## Architecture

An always-on scheduled worker fetches authorised data and writes a versioned snapshot. The worker validates history, units, source dates and release lags, computes deterministic signals and publishes a small read-only JSON response. The personal website fetches that response and renders cards and charts. API credentials stay on the server, never in browser code or the public repository.

The existing personal site can add a route such as /gold/ without replacing its other pages. A private worker on a server or managed scheduler is preferable for dependable refresh. GitHub Actions can support a small prototype, but scheduled jobs can be delayed or disabled after prolonged inactivity. A stale-data state must therefore be visible.

Use provider publication timestamps and a documented bar cutoff, with explicit time zones and holiday calendars. Missing core inputs must return unavailable, not a zero or a bullish default. If a refresh fails, retain the last valid snapshot with a stale flag and its original as-of date. Macro series should have frequency-aware freshness rules rather than being declared stale merely because they are monthly.

## Access and deployment boundary

The research used a Workspace desktop session. LSEG documents that this requires the desktop application on the same machine. A platform session needs the relevant licence, and desktop Workspace is not a server-hosting licence. A public website's display and derived-data permissions must be checked separately. Do not copy the desktop key onto a public worker or assume hiding raw prices alone resolves redistribution rights.

For a public deployment, use an appropriately licensed server API and approved display rights, or validate a public-data implementation as a new model version. FRED rates and BLS CPI can supply the macro inputs. Gold price continuity and permission for public use are the main data decisions. Government macro data and licensed market data should not be treated as one licensing category.

## Forward record

Store immutable timestamped model versions, inputs used, official decisions and next-close paper executions from launch onward. Chart the forward record separately from the historical backtest, including turnover, cash returns and stated costs. Keep a change log when data sources, risk budgets or rules change. This is a forward paper tracker until actual broker execution is separately designed and authorised.

References: [LSEG session and usage documentation](https://developers.lseg.com/en/api-catalog/lseg-data-platform/lseg-data-library-for-python/documentation), [LSEG redistribution](https://www.lseg.com/en/data-analytics/market-data/data-redistribution), [FRED Treasury series](https://fred.stlouisfed.org/series/DGS2), [BLS releases](https://www.bls.gov/bls/news-release/cpi.htm), [GitHub scheduled workflows](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule).
