"""GOLD-001: reproducible, lagged monthly gold timing research.

Run with the bundled Python. Raw downloads and protocol.json are kept separately.
No fitting, no automatic parameter selection, no live orders.
"""
from __future__ import annotations
import calendar
import hashlib
import html
import json
import os
import re
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
OUT = ROOT / "results"
ASOF = pd.Timestamp("2026-11-20")
LABELS = {
    "buy_hold": "Buy and hold",
    "momentum_6": "6M momentum / cash",
    "momentum_12": "12M momentum / cash",
    "momentum_6_12": "6M + 12M momentum / cash",
    "vol_only": "Volatility sizing only",
    "momentum_vol": "6M + 12M + volatility",
    "fed_only": "Fed spread only",
    "full_video": "Video reconstruction (cap 100%)",
    "full_uncapped": "Video reconstruction (uncapped)",
    "MOP_12_long_short_diagnostic": "12M long/short, 15% vol (diagnostic)",
    "cross_asset_12": "Gold + IEF 12M joint regime",
    "static_matched": "Static matched exposure (ex-post diagnostic)",
}
BASE = list(LABELS)[:10]


def read_series(path, column=None, **kwargs):
    frame = pd.read_csv(path, index_col=0, parse_dates=True, **kwargs)
    series = frame[column] if column else frame.iloc[:, 0]
    series = pd.to_numeric(series, errors="coerce").dropna().sort_index()
    assert isinstance(series.index, pd.DatetimeIndex)
    assert not series.index.duplicated().any(), f"Duplicate observations in {path}"
    return series.astype(float)


def load_yahoo(filename):
    doc = json.loads((RAW / filename).read_text())["chart"]["result"][0]
    assert doc["meta"]["dataGranularity"] == "1d", "Reject silently downsampled Yahoo data"
    dates = pd.to_datetime(doc["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    adjusted = doc["indicators"]["adjclose"][0]["adjclose"]
    return pd.Series(adjusted, index=dates, dtype=float).dropna().sort_index()


def load_rf():
    archive = zipfile.ZipFile(RAW / "fama_french_monthly.zip")
    text = archive.read(archive.namelist()[0]).decode()
    values = {}
    for line in text.splitlines():
        if re.match(r"^\d{6},", line):
            parts = line.split(",")
            values[pd.Period(parts[0], freq="M")] = float(parts[-1]) / 100
    return pd.Series(values).sort_index(), text.splitlines()[:8]


def load_dbnomics(filename):
    doc = json.loads((RAW / filename).read_text())["series"]["docs"][0]
    return pd.Series(pd.to_numeric(doc["value"], errors="coerce"), index=pd.to_datetime(doc["period"])).dropna().sort_index()


def load_inputs():
    publisher = read_series(RAW / "goldprice_history.csv", comment="#")
    gold = publisher.loc[(publisher.index.weekday < 5) & (publisher.index < ASOF)]
    mirror = read_series(RAW / "gold_lbma_mirror.csv")
    treasury = read_series(RAW / "fed_treasury_daily.csv", column="RIFLGFCY02_N.B", skiprows=5)
    dgs2_mirror = load_dbnomics("dbnomics_dgs2.json")
    dff = load_dbnomics("dbnomics_dff.json")
    rf, rf_notes = load_rf()
    gld = load_yahoo("gld_yahoo_explicit_daily.json")
    ief = load_yahoo("ief_yahoo_explicit_daily.json")
    overlap = pd.concat([gold.rename("publisher"), mirror.rename("mirror")], axis=1).dropna()
    discrepancy = overlap.publisher / overlap.mirror - 1
    rates_overlap = pd.concat([treasury, dgs2_mirror], axis=1).dropna()
    assert (rates_overlap.iloc[:, 0] - rates_overlap.iloc[:, 1]).abs().max() < 1e-9
    assert gold.gt(0).all() and gld.gt(0).all() and ief.gt(0).all()
    assert discrepancy.abs().quantile(.99) < .001, "Historical independent source comparison failed"
    cutoff_period = min(rf.index[-1], gold.index[-1].to_period("M") - 1,
                        dff.index[-1].to_period("M") - 1, ASOF.to_period("M") - 1)
    cutoff = cutoff_period.to_timestamp("M")
    # If data already reach a later calendar month, last completed month is safe.
    inputs = dict(gold=gold, mirror=mirror, dgs2=treasury, dff=dff, rf=rf, gld=gld, ief=ief, cutoff=cutoff)
    comparison = pd.concat([gold.resample("ME").last().pct_change().rename("spot"),
                            gld.resample("ME").last().pct_change().rename("gld")], axis=1).dropna()
    comparison = comparison.loc[:cutoff]
    audit = {
        "as_of": str(ASOF.date()), "cutoff": str(cutoff.date()),
        "gold_start": str(gold.index[0].date()), "gold_end": str(gold.index[-1].date()),
        "gold_observations": len(gold), "removed_weekend_quotes": int((publisher.index.weekday > 4).sum()),
        "gold_max_calendar_gap_days": int(gold.index.to_series().diff().dt.days.max()),
        "gold_missing_values": int(gold.isna().sum()), "gold_duplicate_dates": int(gold.index.duplicated().sum()),
        "gold_history_source": "GoldPrice.com: publisher identifies LBMA fixes and Metals.dev continuation; not a uniform original benchmark series",
        "historical_crosscheck_n": len(overlap),
        "historical_crosscheck_fraction_identical": float((discrepancy.abs() < 1e-10).mean()),
        "historical_crosscheck_abs_99pct": float(discrepancy.abs().quantile(.99)),
        "historical_crosscheck_over_0_1pct": {str(k.date()): float(v) for k, v in discrepancy[discrepancy.abs() > .001].items()},
        "treasury_source": "Federal Reserve H15 official daily CSV; independently identical to DBnomics mirror over shared observations",
        "fed_funds_source": "Federal Reserve H15 via DBnomics; effective rate, not target midpoint",
        "dgs2_start": str(treasury.index[0].date()), "dff_end": str(dff.index[-1].date()),
        "rf_end": str(rf.index[-1]), "rf_publisher_notes": rf_notes,
        "gld_start": str(gld.index[0].date()), "gld_end": str(gld.index[-1].date()),
        "spot_gld_monthly_return_correlation": float(comparison.spot.corr(comparison.gld)),
        "spot_gld_monthly_tracking_difference_std": float((comparison.spot-comparison.gld).std()),
        "cash_daily_interpolation": "Realized one-month bill return is distributed geometrically across observed price sessions within the month; exactly reconciles to published RF. This is a return-accounting proxy, not an intramonth cash trading model.",
        "limitations": ["Hybrid spot source and source-close timing differences", "Publisher public CSV required expired-TLS fallback; independent overlap audit performed", "No point-in-time vintage archive of small historical data revisions", "No original video source code or exact volatility window", "No fabricated pre-June-1976 2Y signal", "Spot baseline excludes custody and vehicle holding expense; GLD robustness embeds expenses", "Uncapped and short diagnostic assume RF financing / rebate and no borrow spread"],
    }
    return inputs, audit


def make_signals(gold, rf, dgs2, dff, ief=None, vol_window=63, raw_momentum=False):
    monthly_price = gold.resample("ME").last()
    signal_date = gold.index.to_series().resample("ME").last()
    month = monthly_price.index.to_period("M")
    cash_gross = (1 + rf.reindex(month)).to_numpy()
    cash_6 = pd.Series(cash_gross, index=monthly_price.index).rolling(6).apply(np.prod, raw=True) - 1
    cash_12 = pd.Series(cash_gross, index=monthly_price.index).rolling(12).apply(np.prod, raw=True) - 1
    frame = pd.DataFrame({"signal_date": signal_date, "price": monthly_price,
                          "gold_6": monthly_price.pct_change(6), "gold_12": monthly_price.pct_change(12),
                          "cash_6": cash_6, "cash_12": cash_12})
    for horizon in (6, 12):
        valid = frame[f"gold_{horizon}"].notna() & frame[f"cash_{horizon}"].notna()
        threshold = 0 if raw_momentum else frame[f"cash_{horizon}"]
        frame[f"I{horizon}"] = (frame[f"gold_{horizon}"] > threshold).astype(float).where(valid)
    frame["M"] = (frame.I6 + frame.I12) / 2
    daily_return = gold.pct_change()
    if vol_window == "ewma60":
        volatility = daily_return.ewm(com=60, adjust=False, min_periods=63).std(bias=False) * np.sqrt(252)
    else:
        volatility = daily_return.rolling(int(vol_window), min_periods=int(vol_window)).std(ddof=1) * np.sqrt(252)
    frame["vol"] = volatility.reindex(pd.DatetimeIndex(signal_date)).to_numpy()
    prior = pd.DatetimeIndex(signal_date) - pd.offsets.BDay(1)
    frame["rate_observation_cutoff"] = prior
    for name, source in (("dgs2", dgs2), ("dff", dff)):
        positions = source.index.searchsorted(prior, side="right") - 1
        values = np.full(len(prior), np.nan)
        actual_dates = np.full(len(prior), np.datetime64("NaT"), dtype="datetime64[ns]")
        valid = positions >= 0
        values[valid] = source.to_numpy()[positions[valid]]
        actual_dates[valid] = source.index.to_numpy().astype("datetime64[ns]")[positions[valid]]
        frame[name] = values
        frame[f"{name}_observation_date"] = actual_dates
    frame["F"] = (frame.dgs2 < frame.dff).astype(float).where(frame.dgs2.notna() & frame.dff.notna())
    if ief is not None:
        ief_monthly = ief.resample("ME").last()
        frame["ief_12"] = ief_monthly.pct_change(12).reindex(frame.index)
        frame["cross12"] = ((frame.gold_12 > 0) & (frame.ief_12 > 0)).astype(float).where(frame.ief_12.notna() & frame.gold_12.notna())
    return frame


def target_weights(signals, strategy, static_weight=None):
    s = signals
    v = .15 / s.vol.where(s.vol > 0)
    options = {
        "buy_hold": pd.Series(1., index=s.index),
        "momentum_6": s.I6, "momentum_12": s.I12, "momentum_6_12": s.M,
        "vol_only": v.clip(upper=1), "momentum_vol": (s.M * v).clip(upper=1),
        "fed_only": s.F, "full_video": ((s.M+s.F)/2*v).clip(upper=1),
        "full_uncapped": (s.M+s.F)/2*v,
        "MOP_12_long_short_diagnostic": (2*s.I12-1)*v,
        "cross_asset_12": s.get("cross12", pd.Series(np.nan, index=s.index)),
        "static_matched": pd.Series(static_weight if static_weight is not None else np.nan, index=s.index),
    }
    return options[strategy]


def rebalance(gold_value, cash_value, target, cost_rate):
    """Solve costs and target as fraction of post-cost NAV, including shorts."""
    before = gold_value + cash_value
    buying = target * before >= gold_value
    after = ((before + cost_rate*gold_value)/(1+cost_rate*target) if buying
             else (before-cost_rate*gold_value)/(1-cost_rate*target))
    new_gold = target * after
    traded = abs(new_gold-gold_value)
    return new_gold, after-new_gold, traded, before-after


@dataclass
class Simulation:
    daily: pd.DataFrame
    monthly: pd.Series
    trades: pd.DataFrame
    metrics: dict


def simulate(prices, rf, targets, signal_dates, start, end, cost_bps=5,
             annual_expense_bps=0, delay=1, buy_hold=False):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    prior = prices.index[prices.index < start]
    assert len(prior), "Need a pre-inception valuation"
    base_date = prior[-1]
    prices = prices.loc[base_date:end]
    assert prices.index[-1].to_period("M") == end.to_period("M")
    dates = prices.index
    assert prices.loc[start:end].groupby(prices.loc[start:end].index.to_period("M")).size().min() >= 15
    daily_periods = dates[1:].to_period("M")
    count = pd.Series(daily_periods).value_counts()
    cash_rate = rf.reindex(daily_periods).to_numpy()
    assert np.isfinite(cash_rate).all(), "Missing cash returns"
    cash_factors = np.power(1+cash_rate, 1/count.reindex(daily_periods).to_numpy())
    schedule = {}
    for key, value in targets.items():
        date = pd.Timestamp(signal_dates.loc[key])
        if key.to_period("M") < base_date.to_period("M") or date >= end:
            continue
        if not np.isfinite(value):
            raise ValueError(f"Missing signal for {key}")
        position = (1 if delay else 0) if key.to_period("M") == base_date.to_period("M") else int(dates.searchsorted(date, side="right" if delay else "left"))
        if position < len(dates):
            assert dates[position] > date if delay else dates[position] >= date
            schedule[position] = (float(value), date)
    if buy_hold:
        first = 1 if delay else 0
        schedule = {first: (1., base_date)}
    assert (1 if delay else 0) in schedule, "No initial executable signal"
    gold_value, cash_value = 0., 1.
    nav, exposure, turnover, costs = np.ones(len(dates)), np.zeros(len(dates)), np.zeros(len(dates)), np.zeros(len(dates))
    records = []
    cost_rate, fee = cost_bps/10000, annual_expense_bps/10000
    quote = prices.to_numpy()
    for i, date in enumerate(dates):
        if i:
            exposure[i] = gold_value/(gold_value+cash_value)
            days = (date-dates[i-1]).days
            gold_value *= quote[i]/quote[i-1] * np.exp(-fee*days/365.25)
            cash_value *= cash_factors[i-1]
        if i in schedule:
            target, source_date = schedule[i]
            before, old_gold = gold_value+cash_value, gold_value
            gold_value, cash_value, traded, paid = rebalance(gold_value, cash_value, target, cost_rate)
            turnover[i], costs[i] = traded/before, paid/before
            records.append(dict(execution_date=date, signal_date=source_date, target=target,
                                weight_before=old_gold/before, turnover=traded/before,
                                cost=paid/before, nav_before=before, nav_after=gold_value+cash_value))
        nav[i] = gold_value+cash_value
        assert nav[i] > 0 and np.isfinite(nav[i]), "Portfolio insolvent"
    # Common terminal liquidation cost; exposure records continue to describe risk held before liquidation.
    before, old_gold = gold_value+cash_value, gold_value
    gold_value, cash_value, traded, paid = rebalance(gold_value, cash_value, 0, cost_rate)
    nav[-1] = cash_value
    turnover[-1] += traded/before
    costs[-1] += paid/before
    records.append(dict(execution_date=dates[-1], signal_date=pd.NaT, target=0.,
                        weight_before=old_gold/before, turnover=traded/before,
                        cost=paid/before, nav_before=before, nav_after=cash_value))
    daily = pd.DataFrame(dict(nav=nav, exposure=exposure, turnover=turnover, cost=costs), index=dates)
    month_nav = daily.nav.resample("ME").last()
    monthly = month_nav.pct_change()
    # With delay=0 there can be an entry cost on base date; initial capital remains 1.
    monthly.iloc[1] = month_nav.iloc[1] - 1
    monthly = monthly.iloc[1:]
    monthly.name = "return"
    riskfree = rf.reindex(monthly.index.to_period("M")).to_numpy()
    excess = monthly.to_numpy()-riskfree
    years = len(monthly)/12
    n = np.r_[1., daily.nav.to_numpy()]
    excess_sd = excess.std(ddof=1) if len(excess)>1 else np.nan
    metrics = dict(start=str(monthly.index[0].date()), end=str(monthly.index[-1].date()), months=len(monthly),
                   cagr=float(nav[-1]**(1/years)-1), annual_vol=float(monthly.std(ddof=1)*np.sqrt(12)),
                   sharpe=float(np.sqrt(12)*excess.mean()/excess_sd) if excess_sd>0 else None,
                   sharpe_zero=float(np.sqrt(12)*monthly.mean()/monthly.std(ddof=1)) if monthly.std(ddof=1)>0 else None,
                   max_drawdown=float(np.min(n/np.maximum.accumulate(n)-1)),
                   average_exposure=float(exposure[1:].mean()), annual_turnover=float(turnover.sum()/years),
                   final_wealth=float(nav[-1]), total_cost_fraction_sum=float(costs.sum()),
                   max_exposure=float(np.max(exposure)), negative_cash_assumption=bool(np.max(exposure)>1.00001))
    return Simulation(daily, monthly, pd.DataFrame(records), metrics)


def bootstrap_sharpe_difference(a, b, rf, reps=2000, block=12):
    x = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    f = rf.reindex(x.index.to_period("M")).to_numpy()
    aa, bb = x.a.to_numpy()-f, x.b.to_numpy()-f
    rng = np.random.default_rng(20261120)
    n = len(x)
    starts = rng.integers(0, n, size=(reps, int(np.ceil(n/block))))
    indices = ((starts[...,None]+np.arange(block)) % n).reshape(reps,-1)[:,:n]
    def sharpe_rows(y):
        return np.sqrt(12)*y.mean(axis=1)/y.std(axis=1,ddof=1)
    difference = sharpe_rows(aa[indices])-sharpe_rows(bb[indices])
    return {"delta_sharpe": float(np.sqrt(12)*(aa.mean()/aa.std(ddof=1)-bb.mean()/bb.std(ddof=1))),
            "ci_95_low": float(np.quantile(difference,.025)), "ci_95_high": float(np.quantile(difference,.975)),
            "bootstrap_fraction_delta_positive": float(np.mean(difference>0)), "months": n, "block_months": block, "replications": reps}


def conditional_diagnostics(signals, gold, rf, start, end):
    monthly_price = gold.resample("ME").last()
    forward = monthly_price.pct_change().shift(-1)
    cash = pd.Series(rf.reindex(monthly_price.index.to_period("M")).to_numpy(), index=monthly_price.index).shift(-1)
    d = signals.copy()
    d["forward_excess"] = forward-cash
    forward_dates = d.index + pd.offsets.MonthEnd(1)
    d = d.loc[(forward_dates >= pd.Timestamp(start)) & (forward_dates <= pd.Timestamp(end))]
    result = []
    for horizon in (6,12):
        for state in (0,1):
            x = d.loc[d[f"I{horizon}"]==state,"forward_excess"].dropna()
            result.append(dict(lookback=horizon, state=state, months=len(x),
                               mean_next_month_excess=float(x.mean()), annualized_mean_excess=float(12*x.mean()),
                               next_month_win_rate=float((x>0).mean())))
    return result


def run_all():
    OUT.mkdir(exist_ok=True)
    inputs, audit = load_inputs()
    (OUT/"data_audit.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding="utf-8")
    s = make_signals(inputs["gold"],inputs["rf"],inputs["dgs2"],inputs["dff"],inputs["ief"])
    s.to_csv(OUT/"monthly_signals.csv",index_label="month_end")
    end = inputs["cutoff"]
    periods = {"long_common": ("1976-07-01",end), "2005_onward":("2005-01-01",end),
               "pre_2005":("1976-07-01","2004-12-31"), "2005_2014":("2005-01-01","2014-12-31"),
               "2015_onward":("2015-01-01",end), "2020_onward":("2020-01-01",end)}
    summary, simulations = [], {}
    for period, (start, stop) in periods.items():
        for strategy in BASE:
            result = simulate(inputs["gold"],inputs["rf"],target_weights(s,strategy),s.signal_date,start,stop,buy_hold=strategy=="buy_hold")
            simulations[(period,strategy)] = result
            summary.append(dict(dataset="spot",period=period,strategy=strategy,**result.metrics))
        print(f"Completed {period}",flush=True)
    # Earlier history available for directional rules, but not for full Fed blend.
    for strategy in ("buy_hold","momentum_6","momentum_12","momentum_6_12","vol_only","momentum_vol"):
        result = simulate(inputs["gold"],inputs["rf"],target_weights(s,strategy),s.signal_date,"1971-01-01",end,buy_hold=strategy=="buy_hold")
        simulations[("1971_onward",strategy)] = result
        summary.append(dict(dataset="spot",period="1971_onward",strategy=strategy,**result.metrics))
    # ETF execution from 2005, using long spot signal history for warmup.
    for strategy in [*BASE,"cross_asset_12"]:
        result = simulate(inputs["gld"],inputs["rf"],target_weights(s,strategy),s.signal_date,"2005-01-01",end,buy_hold=strategy=="buy_hold")
        simulations[("gld_2005",strategy)] = result
        summary.append(dict(dataset="GLD_execution_spot_signals",period="2005_onward",strategy=strategy,**result.metrics))
    # Fully ETF-based signals after a genuine 12M observation history exists.
    sg = make_signals(inputs["gld"],inputs["rf"],inputs["dgs2"],inputs["dff"],inputs["ief"])
    for strategy in ("buy_hold","momentum_6_12","momentum_vol","full_video","cross_asset_12"):
        result = simulate(inputs["gld"],inputs["rf"],target_weights(sg,strategy),sg.signal_date,"2005-12-01",end,buy_hold=strategy=="buy_hold")
        summary.append(dict(dataset="GLD_execution_GLD_signals",period="2005_12_onward",strategy=strategy,**result.metrics))
    pd.DataFrame(summary).to_csv(OUT/"summary.csv",index=False)
    for period in ("long_common","2005_onward","1971_onward","gld_2005"):
        available = {strategy:run for (p,strategy),run in simulations.items() if p==period}
        pd.DataFrame({k:v.monthly for k,v in available.items()}).to_csv(OUT/f"returns_{period}.csv",index_label="month_end")
        pd.DataFrame({k:v.daily.nav for k,v in available.items()}).to_csv(OUT/f"equity_{period}.csv",index_label="date")
        if "full_video" in available:
            available["full_video"].trades.to_csv(OUT/f"trades_{period}.csv",index=False)
    # Fully disclose a small predeclared robustness set; do not select a winner.
    robustness = []
    configs = [("base",s,5,0,1),("cost_0bps",s,0,0,1),("cost_20bps",s,20,0,1),
               ("expense_40bps",s,5,40,1),("same_close_execution",s,5,0,0),
               ("raw_price_momentum",make_signals(inputs["gold"],inputs["rf"],inputs["dgs2"],inputs["dff"],raw_momentum=True),5,0,1)]
    for window in (21,126,252,"ewma60"):
        configs.append((f"vol_{window}",make_signals(inputs["gold"],inputs["rf"],inputs["dgs2"],inputs["dff"],vol_window=window),5,0,1))
    for name, signals, cost, expense, delay in configs:
        for period in ("long_common","2005_onward"):
            start,stop=periods[period]
            for strategy in ("buy_hold","momentum_vol","full_video"):
                result=simulate(inputs["gold"],inputs["rf"],target_weights(signals,strategy),signals.signal_date,start,stop,
                                cost_bps=cost,annual_expense_bps=expense,delay=delay,buy_hold=strategy=="buy_hold")
                robustness.append(dict(variant=name,period=period,strategy=strategy,**result.metrics))
    pd.DataFrame(robustness).to_csv(OUT/"robustness.csv",index=False)
    confidence=[]
    for period in ("long_common","2005_onward"):
        for a,b in (("full_video","buy_hold"),("momentum_vol","buy_hold"),("full_video","momentum_vol"),("momentum_12","momentum_6")):
            confidence.append(dict(period=period,strategy_a=a,strategy_b=b,
                                   **bootstrap_sharpe_difference(simulations[(period,a)].monthly,simulations[(period,b)].monthly,inputs["rf"])))
    pd.DataFrame(confidence).to_csv(OUT/"bootstrap.csv",index=False)
    conditional=[]
    for period in ("long_common","2005_onward"):
        start,stop=periods[period]
        conditional.extend(dict(period=period,**row) for row in conditional_diagnostics(s,inputs["gold"],inputs["rf"],start,stop))
    pd.DataFrame(conditional).to_csv(OUT/"conditional_momentum.csv",index=False)
    claims=[]
    for period,target,bh_target in (("long_common",.50,.20),("2005_onward",.71,.53)):
        full=simulations[(period,"full_video")].metrics
        hold=simulations[(period,"buy_hold")].metrics
        claims.append(dict(period=period,video_strategy_sharpe=target,reconstructed_sharpe=full["sharpe"],
                           difference=full["sharpe"]-target,reconstructed_zero_rate_sharpe=full["sharpe_zero"],
                           video_buy_hold_sharpe=bh_target,buy_hold_sharpe=hold["sharpe"],
                           note="Dates and unspecified implementation differ; not an exact replication"))
    pd.DataFrame(claims).to_csv(OUT/"video_claim_comparison.csv",index=False)
    metadata=dict(protocol_sha256=hashlib.sha256((ROOT/"protocol.json").read_bytes()).hexdigest(),
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  numpy_version=np.__version__,pandas_version=pd.__version__,cutoff=str(end.date()),
                  method="Fixed-rule reconstruction; no optimization; all metrics from simulated price/cash ledger")
    (OUT/"run_metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    make_charts_and_report(pd.DataFrame(summary),pd.DataFrame(robustness),pd.DataFrame(confidence),pd.DataFrame(conditional),simulations,audit)
    print(pd.DataFrame(summary).query("dataset=='spot' and period in ['long_common','2005_onward']")[["period","strategy","cagr","sharpe","sharpe_zero","max_drawdown"]].to_string(index=False),flush=True)


def make_charts_and_report(summary,robustness,confidence,conditional,simulations,audit):
    sys.path.insert(0,str(ROOT/".deps"))
    os.environ.setdefault("MPLCONFIGDIR",str(ROOT/"mpl_config"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.18})
    colors={"buy_hold":"#9a741c","momentum_6_12":"#4777b3","momentum_vol":"#20877b","full_video":"#a84e69"}
    for period,title in (("long_common","July 1976 onward"),("2005_onward","January 2005 onward")):
        fig,axes=plt.subplots(2,1,figsize=(12,7.4),sharex=True,gridspec_kw={"height_ratios":[2,1]},layout="constrained")
        for strategy,color in colors.items():
            daily=simulations[(period,strategy)].daily
            axes[0].plot(daily.index,daily.nav,label=LABELS[strategy],color=color,lw=1.5)
            nav=np.r_[1.,daily.nav.to_numpy()]
            draw=(nav/np.maximum.accumulate(nav)-1)[1:]
            axes[1].plot(daily.index,draw*100,color=color,lw=1)
        axes[0].set_yscale("log")
        axes[0].set_ylabel("Growth of USD 1 (log scale)")
        axes[1].set_ylabel("Drawdown (%)")
        axes[0].legend(loc="upper left",frameon=False,ncol=2,fontsize=9)
        axes[0].set_title(f"Gold timing reconstruction | {title} to {audit['cutoff']}",loc="left",fontweight="bold")
        fig.savefig(OUT/f"equity_drawdown_{period}.png",dpi=170)
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,4.5),layout="constrained")
    selected=summary.query("dataset=='spot' and period in ['long_common','2005_onward']")
    order=["buy_hold","momentum_6","momentum_12","momentum_6_12","vol_only","momentum_vol","full_video"]
    x=np.arange(len(order))
    for j,(period,color) in enumerate((("long_common","#557b9d"),("2005_onward","#a84e69"))):
        vals=selected.query("period==@period").set_index("strategy").reindex(order).sharpe
        ax.bar(x+(j-.5)*.35,vals,width=.35,color=color,label="1976-07 to 2026-09" if period=="long_common" else "2005-01 to 2026-09")
    ax.set_xticks(x,["Hold","6M","12M","6+12M","Vol only","Momentum\n+ vol","Full video"])
    ax.set_ylabel("Annualized excess Sharpe")
    ax.set_title("Component comparison | 5 bps one-way cost",loc="left",fontweight="bold")
    ax.legend(frameon=False)
    fig.savefig(OUT/"component_sharpe.png",dpi=170)
    plt.close(fig)
    def table(df):
        return df.to_html(index=False,border=0,float_format=lambda x:f"{x:.4f}",classes="data")
    sources=json.loads((ROOT/"source_manifest.json").read_text())
    links="".join(f'<li><a href="{html.escape(row["url"],quote=True)}">{html.escape(row["name"])}</a> — {html.escape(row.get("error","downloaded; SHA-256 in source_manifest.json"))}</li>' for row in sources)
    headline=summary.query("dataset=='spot' and period in ['long_common','2005_onward'] and strategy in ['buy_hold','momentum_vol','full_video']").copy()
    headline=headline[["period","strategy","cagr","annual_vol","sharpe","max_drawdown","average_exposure"]]
    headline["period"]=headline.period.map({"long_common":"1976/07—2026/09","2005_onward":"2005/01—2026/09"})
    headline["strategy"]=headline.strategy.map({"buy_hold":"买入持有","momentum_vol":"6+12月动量＋波动率","full_video":"视频完整策略重建"})
    for column in ("cagr","annual_vol","max_drawdown","average_exposure"):
        headline[column]=headline[column].map(lambda x:f"{x:.2%}")
    headline["sharpe"]=headline.sharpe.map(lambda x:f"{x:.3f}")
    headline.columns=["样本","策略","年化收益","年化波动","超额夏普","最大回撤","平均黄金仓位"]
    claim_table=pd.read_csv(OUT/"video_claim_comparison.csv")
    body=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GOLD-001 回测研究</title>
<style>body{{font:16px/1.7 system-ui,'Microsoft YaHei',sans-serif;color:#22303d;max-width:1200px;margin:36px auto;padding:0 24px}}h1,h2{{line-height:1.3}}a{{color:#245e9b}}img{{width:100%;height:auto}}.scroll{{overflow:auto}}table{{border-collapse:collapse;font-size:13px;width:100%;white-space:nowrap}}td,th{{padding:8px 10px;text-align:right;border-bottom:1px solid #dce2e8}}th{{background:#edf2f6}}td:first-child,th:first-child{{text-align:left}}code{{background:#eef2f6;padding:2px 5px}}.note{{border-left:4px solid #a84e69;padding:10px 18px;background:#f8f1f3}}li{{margin:8px 0}}</style>
<h1>GOLD-001：黄金动量、利率与仓位管理</h1><p>研究日期：2026-11-20 · 数据终点：{audit['cutoff']} · 固定规则重建，未调参匹配视频数字。</p>
<p class="note">这份报告检验视频策略的可复现重建。由于原视频未说明波动率窗口、调仓时点、现金口径等，结果不能称为原作者回测的精确复现。完整策略最早从1976年7月开始；更早时期不补造两年期利率。RF月收益数据截至2026年9月，所以没有把2026年第四季度编入主结果。</p>
<h2>动量赚的是什么</h2><p>六个月、十二个月是回看期。每月末比较黄金与同期间短期国库券累计收益，分别产生0/1信号；平均后为0、50%、100%。下一交易日收盘执行，持有至下一次调仓，期间允许权重随价格漂移。六个月更快识别变化，也更容易反复交易；十二个月更平滑，但反转时更慢。盈利假设是趋势延续和避开持续负超额收益，而非仅因过去涨了就保证未来上涨。黄金本身的长期风险溢价也会让策略赚钱，因此需要对照持有黄金与单独波动率管理。</p>
<h2>文献依据与边界</h2><ul>
<li><a href="https://doi.org/10.1016/j.jfineco.2011.11.003">Moskowitz, Ooi & Pedersen (2012), Time Series Momentum</a>：经典规则为过去12个月自身超额收益的符号、每月调仓、事前波动率调整；原论文跨58种期货/远期，做多也做空。本研究的6+12月、只做多及15%目标是独立重建，未把原论文组合夏普当作黄金单资产夏普。</li>
<li><a href="https://doi.org/10.1016/j.irfa.2018.11.008">Baur, Dichtl, Drobetz & Wendt (2020；2018年稿), Investing in gold – Market timing or buy-and-hold?</a>：黄金专门研究，比较4000多个择时规则；部分改善局限于特定时期，多重检验后不稳健。这里采用其黄金/现金比较和控制数据挖掘的研究设计，未声称复现其4000条规则。</li>
<li><a href="https://doi.org/10.1016/j.finmar.2016.05.003">Kim, Tse & Wald (2016), Time series momentum and volatility scaling</a>：帮助区分动量方向与风险缩放的贡献，故必须包含“仅波动率管理”对照。</li>
<li><a href="https://quantpedia.com/cross-asset-price-based-regimes-for-gold/">Dujava / Quantpedia (2026), Cross-Asset Price-Based Regimes for Gold</a>：另一条独立候选——黄金及IEF过去12个月总回报都大于0时持有黄金。属于从业者研究，未视为同行评审论文；其内部重建的1970年代债券数据未公开，因此本研究只用实际IEF存在后的数据测试。</li></ul>
<h2>固定的交易规则</h2><p><code>M = (I(gold6 &gt; cash6) + I(gold12 &gt; cash12))/2</code><br><code>F = I(2Y yield &lt; effective Fed funds rate)</code><br><code>w = min(1, (M+F)/2 × 15%/vol63)</code></p><p>vol63为过去63个交易日日收益的样本标准差乘√252。利率仅使用信号日前至少一个工作日的观测。下一个可用交易日收盘才执行。每次交易收取单边5基点，起始建仓与终止清仓都计费；剩余资金获得RF。主现货结果不扣保管费，另列每年40基点费用情景；GLD实际价格结果已包含基金费用。15%是仓位缩放常数，不能保证组合实现15%波动。两条动量与利率信号是加法，利率不是强制确认门槛。未设上限版本单独列示。</p>
<h2>主要结果与视频数字</h2><p>首版重建长期夏普约0.49，与视频0.50接近；2005年后的现货版本约0.79，与视频0.71不同。无交易成本的长期对照约0.50。由于起止日期和未公布参数不同，不能称作精确复现。完整策略在长期样本中不及“动量＋波动率”的夏普，2005年后则略高；其利率信号增量的分块bootstrap置信区间跨越0。完整策略在2005年后主要用较低年化收益换取较小波动和回撤。</p><div class="scroll">{table(headline)}</div><div class="scroll">{table(claim_table)}</div><p>其余明细表和CSV中的收益率与回撤以小数保存：0.10代表10%。sharpe扣除对应月RF；sharpe_zero假设基准利率为0，仅供口径核对。max_drawdown基于每日净值。cagr为几何年化收益；annual_vol为月收益波动年化。</p>
<img src="component_sharpe.png" alt="各组件夏普比率对比"><img src="equity_drawdown_long_common.png" alt="长期净值与回撤"><img src="equity_drawdown_2005_onward.png" alt="2005年起净值与回撤">
<h2>六个月、十二个月的条件收益</h2><p>state=1表示过去黄金跑赢现金；state=0表示未跑赢。表中是其后一个月黄金的超额收益，不是过去窗口收益。这是滞后月末理想信号诊断，不含实际执行延迟和费用；真实交易表现见上表。</p><div class="scroll">{table(conditional)}</div>
<h2>差异的不确定性</h2><p>成对循环分块bootstrap：12个月区块，2000次，固定种子20261120。置信区间是历史样本描述，不是新策略拥有真正样本外记录的证明。跨越0意味着不能凭点估计断言风险调整表现更优。bootstrap_fraction_delta_positive是重采样中差值为正的比例，不是未来胜率。</p><div class="scroll">{table(confidence)}</div>
<h2>全部预声明的敏感性结果</h2><p>没有按结果选择窗口。包括21/63/126/252日、EWMA(com=60)、不同成本、保管费用、当日收盘执行以及以零替代现金的动量门槛。same_close_execution是乐观时点对照，不是主结果。</p><div class="scroll">{table(robustness)}</div>
<h2>ETF执行与分时期结果</h2><p>GLD_execution_spot_signals用长历史黄金信号、实际GLD价格执行，可覆盖2005年全年。GLD_execution_GLD_signals全部用GLD，只能在真实12个月历史形成后从2005年12月开始。IEF采用调整后价格以包含分红。12M long/short是MOP思路诊断，目标15%而非原论文40%，不能称作原论文精确复现。</p><div class="scroll">{table(summary)}</div>
<h2>数据审计与限制</h2><pre style="white-space:pre-wrap">{html.escape(json.dumps(audit,indent=2,ensure_ascii=False))}</pre>
<h2>可复现文件</h2><ul><li><a href="video_claim_comparison.csv">与视频数字对照</a></li><li><a href="summary.csv">所有主结果</a> · <a href="robustness.csv">敏感性</a> · <a href="bootstrap.csv">置信区间</a></li><li><a href="monthly_signals.csv">逐月信号及输入日期</a> · <a href="trades_long_common.csv">长期逐笔调仓账本</a></li><li><a href="../protocol.json">研究规则</a> · <a href="../source_manifest.json">来源及文件哈希</a> · <a href="run_metadata.json">运行版本</a> · <a href="../backtest.py">回测代码</a></li></ul>
<h2>原始来源与失败下载记录</h2><ul>{links}</ul></html>'''
    (OUT/"report.html").write_text(body,encoding="utf-8")


def render_existing():
    simulations={}
    for period in ("long_common","2005_onward"):
        equity=pd.read_csv(OUT/f"equity_{period}.csv",index_col=0,parse_dates=True)
        for strategy in equity:
            simulations[(period,strategy)]=Simulation(pd.DataFrame({"nav":equity[strategy]}),pd.Series(dtype=float),pd.DataFrame(),{})
    make_charts_and_report(pd.read_csv(OUT/"summary.csv"),pd.read_csv(OUT/"robustness.csv"),
                          pd.read_csv(OUT/"bootstrap.csv"),pd.read_csv(OUT/"conditional_momentum.csv"),
                          simulations,json.loads((OUT/"data_audit.json").read_text(encoding="utf-8")))
    print("Rendered existing verified results without recalculating strategies.")


if __name__=="__main__":
    render_existing() if "--render-only" in sys.argv else run_all()
