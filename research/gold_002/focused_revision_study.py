"""Retrospective fixed forecast pairs and accounting diagnostics requested by the author."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import sys
import os

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'gold_001/.deps'))
import numpy as np
import pandas as pd
from data_audit import legacy,licensed_series

OUT=ROOT/'analysis/focused_revision_2026_11_29'
SAMPLE='spot_release_verified'
PAIRS={'momentum_reserves_forecast':['individual_momentum','individual_reserves'],
       'momentum_inflation_forecast':['individual_momentum','individual_inflation']}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def block_metrics(run,rf,first,last):
    take=run.monthly.loc[first:last]
    excess=take.to_numpy()-rf.reindex(take.index.to_period('M')).to_numpy()
    daily=run.daily.loc[pd.Timestamp(first):pd.Timestamp(last)+pd.offsets.MonthEnd(0)]
    return dict(months=len(take),cagr=float(np.prod(1+take)**(12/len(take))-1),
                sharpe=float(np.sqrt(12)*excess.mean()/excess.std(ddof=1)),
                arithmetic_annual_excess=float(12*excess.mean()),annual_excess_vol=float(np.sqrt(12)*excess.std(ddof=1)),
                average_exposure=float(daily.exposure.mean()),annual_turnover=float(daily.turnover.sum()*12/len(take)))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    source_paths=['analysis/forecasts_spot_release_verified.csv','analysis/strategy_comparison.csv',
                  'analysis/strategy_ledgers.csv.gz','analysis/strategy_monthly_returns.csv.gz',
                  'analysis/strategy_subperiods.csv','audit/features_spot.csv','raw/licensed/gold_spot_daily.json','raw/fama_french_monthly.zip']
    hashes={name:sha(ROOT/name) for name in source_paths}
    plan=dict(created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),status='RETROSPECTIVE AUTHOR REQUEST',
        new_forecasts=PAIRS,combination='Arithmetic mean of the two frozen one month excess return forecasts',
        mapping='If mean forecast positive hold min(1,0.16/historical EWMA vol), otherwise Treasury bills',
        execution='Identical next close execution, cash accrual, 5 bps transaction costs and final liquidation as original study',
        dates='March 2004 through October 2025',selection='Both specified pairs reported without selection or parameter tuning',
        diagnostics='Descriptive existing portfolios and exact daily arithmetic exposure and transaction cost attribution',
        causal_status='Accounting decomposition and component comparisons do not identify an economic regime cause',
        original_sources=hashes)
    (OUT/'addendum.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    forecasts=pd.read_csv(ROOT/source_paths[0],index_col=0,parse_dates=True)
    forecasts.signal_date=pd.to_datetime(forecasts.signal_date)
    assert (pd.to_datetime(forecasts.last_training_outcome)<=forecasts.signal_date).all()
    features=pd.read_csv(ROOT/'audit/features_spot.csv',index_col=0,parse_dates=True).reindex(forecasts.index)
    price=licensed_series('gold_spot_daily','BID');price=price.loc[price.index.weekday<5]
    rf,_=legacy.load_rf()
    start=pd.Timestamp('2004-03-01');end=pd.Timestamp('2025-10-31')
    m=features.M;f=features.F;v=forecasts.vol;size=(.16/v).clip(0,1)
    targets={
      'buy_hold':pd.Series(1.,index=forecasts.index),
      'vol_only':size,'momentum_only':m,'policy_only':f,
      'momentum_policy':(m+f)/2,'momentum_vol':(m*.16/v).clip(0,1),
      'policy_vol':(f*.16/v).clip(0,1),'video_rule':((m+f)/2*.16/v).clip(0,1),
      'equal_combination':size.where(forecasts.equal_combination>0,0),
      'joint_ols':size.where(forecasts.joint_ols>0,0)}
    pair_forecasts=pd.DataFrame(index=forecasts.index)
    for name,cols in PAIRS.items():
        pair_forecasts[name]=forecasts[cols].mean(axis=1)
        targets[name]=size.where(pair_forecasts[name]>0,0)
    original=pd.read_csv(ROOT/'analysis/strategy_comparison.csv').query('sample==@SAMPLE').set_index('strategy')
    runs={};performance=[];daily=[];month=[]
    for name,target in targets.items():
        assert target.between(0,1).all()
        run=legacy.simulate(price,rf,target,forecasts.signal_date,start,end,cost_bps=5,buy_hold=name=='buy_hold')
        runs[name]=run
        if name in original.index:
            for field in ['cagr','sharpe','max_drawdown','final_wealth','annual_turnover']:
                np.testing.assert_allclose(run.metrics[field],original.loc[name,field],rtol=1e-10,atol=1e-11)
        performance.append(dict(strategy=name,classification='new fixed forecast pair' if name in PAIRS else 'existing frozen strategy',**run.metrics))
        x=run.daily.reset_index(names='date');x['strategy']=name;daily.append(x)
        month.extend(dict(date=str(date.date()),strategy=name,return_value=float(value)) for date,value in run.monthly.items())
    pd.DataFrame(performance).to_csv(OUT/'performance.csv',index=False)
    pd.concat(daily,ignore_index=True).to_csv(OUT/'daily_ledgers.csv.gz',index=False,compression='gzip')
    pd.DataFrame(month).to_csv(OUT/'monthly_returns.csv',index=False)
    pair_forecasts.to_csv(OUT/'pair_forecasts_local.csv')
    # Added after inspecting the period decomposition. This is a retrospective
    # fee diagnostic, not a new trading candidate or an optimized cost assumption.
    for alias,base_name in [('video_rule_no_cost','video_rule'),('buy_hold_no_cost','buy_hold')]:
        runs[alias]=legacy.simulate(price,rf,targets[base_name],forecasts.signal_date,start,end,cost_bps=0,buy_hold=base_name=='buy_hold')
    blocks=[('2004-03','2014-12'),('2015-01','2025-10'),('2004-03','2008-12'),('2009-01','2014-12'),('2015-01','2019-12'),('2020-01','2025-10')]
    partitions=[];states=[];attribution=[]
    for first,last in blocks:
        for name,run in runs.items():
            partitions.append(dict(first=first,last=last,strategy=name,**block_metrics(run,rf,first,last)))
        keys=forecasts.target_month.between(first,last)
        bh=runs['buy_hold'].monthly
        bh_excess=pd.Series(bh.to_numpy()-rf.reindex(bh.index.to_period('M')).to_numpy(),index=bh.index.to_period('M'))
        future=bh_excess.reindex(pd.PeriodIndex(forecasts.loc[keys,'target_month'],freq='M')).to_numpy()
        for family,state in [('momentum',m.loc[keys]),('policy',f.loc[keys])]:
            for value in sorted(state.unique()):
                selected=state.to_numpy()==value
                states.append(dict(first=first,last=last,family=family,state=float(value),months=int(selected.sum()),
                    mean_gold_monthly_excess=float(future[selected].mean()),positive_gold_months=int((future[selected]>0).sum())))
        # Arithmetic active return attribution is exact at daily frequency.
        base=runs['video_rule'].daily
        dates=base.index
        returns=price.reindex(dates).pct_change().iloc[1:]
        periods=dates[1:].to_period('M')
        n=pd.Series(periods).value_counts()
        cash=np.power(1+rf.reindex(periods).to_numpy(),1/n.reindex(periods).to_numpy())-1
        market_excess=returns.to_numpy()-cash
        full_weight=base.exposure.iloc[1:].to_numpy()
        hold_weight=runs['buy_hold'].daily.exposure.iloc[1:].to_numpy()
        portfolio_return=base.nav.pct_change().iloc[1:].to_numpy()
        hold_return=runs['buy_hold'].daily.nav.pct_change().iloc[1:].to_numpy()
        full_cost=full_weight*returns.to_numpy()+(1-full_weight)*cash-portfolio_return
        hold_cost=hold_weight*returns.to_numpy()+(1-hold_weight)*cash-hold_return
        exposure_effect=(full_weight-hold_weight)*market_excess
        cost_effect=-(full_cost-hold_cost)
        np.testing.assert_allclose(exposure_effect+cost_effect,portfolio_return-hold_return,rtol=1e-9,atol=2e-15)
        selected=(periods>=pd.Period(first))&(periods<=pd.Period(last))
        years=(pd.Period(last).ordinal-pd.Period(first).ordinal+1)/12
        for component,values in [('positive_gold_excess_exposure',exposure_effect*(market_excess>0)),
                                 ('negative_gold_excess_exposure',exposure_effect*(market_excess<=0)),
                                 ('incremental_cost',cost_effect),('total_active',portfolio_return-hold_return)]:
            attribution.append(dict(first=first,last=last,component=component,
                annualised_sum_daily_returns=float(values[selected].sum()/years),
                definition='Arithmetic sum of daily contributions divided by years, not CAGR or a monthly alpha'))
    pd.DataFrame(partitions).to_csv(OUT/'subperiod_diagnostics.csv',index=False)
    pd.DataFrame(states).to_csv(OUT/'signal_state_diagnostics.csv',index=False)
    pd.DataFrame(attribution).to_csv(OUT/'exposure_attribution.csv',index=False)
    assert all(sha(ROOT/name)==digest for name,digest in hashes.items())
    receipt=dict(completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),new_pairs=2,existing_portfolios_reconciled=len(targets)-2,
        original_inputs_unchanged=True,chronological_forecasts_reused=True,daily_active_return_attribution_reconciled=True,
        additional_diagnostic='Zero cost versions of the existing full rule and buy and hold, added after initial period inspection',
        code_sha256=sha(Path(__file__)),classification='Retrospective descriptive extension, no new significance claim')
    (OUT/'verification.json').write_text(json.dumps(receipt,indent=2))
    print(pd.DataFrame(performance)[['strategy','cagr','sharpe','max_drawdown']].to_string(index=False))
    print(pd.DataFrame(partitions).query("strategy in ['buy_hold','video_rule','momentum_vol','momentum_policy']").to_string(index=False))
    print(pd.DataFrame(attribution).to_string(index=False))


if __name__=='__main__':main()
