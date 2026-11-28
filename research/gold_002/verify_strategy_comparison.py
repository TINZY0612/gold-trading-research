"""Independent cash and gold accounting for all presentation portfolios."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import numpy as np
import pandas as pd
from data_audit import legacy,licensed_series

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'


def check_path(d,t,price,rf,metrics):
    d=d.sort_values('date').set_index('date')
    dates=d.index;quotes=price.reindex(dates).to_numpy()
    assert np.isfinite(quotes).all()
    periods=dates[1:].to_period('M');counts=pd.Series(periods).value_counts()
    cash_factors=np.power(1+rf.reindex(periods).to_numpy(),1/counts.reindex(periods).to_numpy())
    schedule={date:rows for date,rows in t.groupby('execution_date',sort=False)}
    g=0.;c=1.;nav=[];exposure=[];turnover=[];cost=[]
    for i,date in enumerate(dates):
        exposure.append(g/(g+c) if i else 0.)
        if i:g*=quotes[i]/quotes[i-1];c*=cash_factors[i-1]
        total_turn=0.;total_cost=0.
        if date in schedule:
            for _,trade in schedule[date].iterrows():
                before=g+c;w=float(trade.target)
                if w>=g/before:new_g=w*(before+.0005*g)/(1+.0005*w)
                else:new_g=w*(before-.0005*g)/(1-.0005*w)
                traded=abs(new_g-g);fee=.0005*traded
                np.testing.assert_allclose([trade.nav_before,trade.nav_after,trade.turnover,trade.cost],
                                           [before,before-fee,traded/before,fee/before],rtol=1e-9,atol=1e-10)
                g=new_g;c=before-fee-g
                assert c>=-1e-10 and g>=-1e-10
                total_turn+=traded/before;total_cost+=fee/before
                if pd.notna(trade.signal_date):assert date>trade.signal_date
        nav.append(g+c);turnover.append(total_turn);cost.append(total_cost)
    for name,expected in [('nav',nav),('exposure',exposure),('turnover',turnover),('cost',cost)]:
        np.testing.assert_allclose(d[name],expected,rtol=1e-9,atol=1e-10)
    assert abs(g)<1e-10
    nav=pd.Series(nav,index=dates)
    monthly=nav.resample('ME').last().pct_change().iloc[1:]
    excess=monthly.to_numpy()-rf.reindex(monthly.index.to_period('M')).to_numpy()
    sharpe=np.sqrt(12)*excess.mean()/excess.std(ddof=1) if excess.std(ddof=1)>1e-12 else np.nan
    expected=[nav.iloc[-1]**(12/len(monthly))-1,monthly.std(ddof=1)*np.sqrt(12),
              (nav/nav.cummax()-1).min(),nav.iloc[-1],sum(turnover)/(len(monthly)/12)]
    np.testing.assert_allclose(metrics[['cagr','annual_vol','max_drawdown','final_wealth','annual_turnover']].to_numpy(dtype=float),expected,rtol=1e-9,atol=1e-10)
    if np.isnan(sharpe):assert pd.isna(metrics.sharpe)
    else:np.testing.assert_allclose(metrics.sharpe,sharpe,atol=1e-10)
    return monthly


def main():
    inputs,_=legacy.load_inputs();rf=inputs['rf']
    spot=licensed_series('gold_spot_daily','BID');spot=spot.loc[spot.index.weekday<5]
    counts=0;months=0
    for prefix,group_key,perf_name,trade_name,ledger_name in [
        ('original','sample','strategy_comparison.csv','strategy_trades.csv.gz','strategy_ledgers.csv.gz'),
        ('implied','asset','implied_sizing_performance.csv','implied_sizing_trades.csv.gz','implied_sizing_ledgers.csv.gz')]:
        perf=pd.read_csv(OUT/perf_name)
        ledgers=pd.read_csv(OUT/ledger_name,parse_dates=['date'])
        trades=pd.read_csv(OUT/trade_name,parse_dates=['execution_date','signal_date'])
        signals=pd.read_csv(OUT/'implied_sizing_signals.csv',parse_dates=['signal_date','quote_date']) if prefix=='implied' else None
        for (sample,name),d in ledgers.groupby([group_key,'strategy'],sort=False):
            price=inputs['gld'] if sample=='gld' else spot
            t=trades[(trades[group_key]==sample)&(trades.strategy==name)]
            metrics=perf[(perf[group_key]==sample)&(perf.strategy==name)].iloc[0]
            monthly=check_path(d,t,price,rf,metrics);counts+=1;months+=len(monthly)
            if prefix=='original':
                fc=pd.read_csv(OUT/f'forecasts_{sample}.csv',index_col=0,parse_dates=True)
                features=pd.read_csv(ROOT/('audit/features_gld.csv' if sample=='gld' else 'audit/features_spot.csv'),index_col=0,parse_dates=True)
                assert (pd.to_datetime(fc.last_training_outcome)<=pd.to_datetime(fc.signal_date)).all()
                for _,trade in t[t.signal_date.notna()].iterrows():
                    if name in ['bills','buy_hold']:expected=0. if name=='bills' else 1.
                    else:
                        key=trade.signal_date.to_period('M').to_timestamp('M');row=fc.loc[key];feature=features.loc[key]
                        if name.startswith('individual_') or name in ['historical_mean','equal_combination','joint_ols','ridge','training_selected']:
                            expected=min(1,.16/row.vol) if row[name]>0 else 0.
                        else:
                            m=feature.M;f=feature.F;v=.16/row.vol
                            expected=min(1,dict(momentum_only=m,policy_only=f,momentum_policy=(m+f)/2,
                                               vol_only=v,momentum_vol=m*v,policy_vol=f*v,video_rule=(m+f)/2*v)[name])
                    np.testing.assert_allclose(trade.target,expected,atol=1e-12)
            else:
                sf=signals[signals.asset==sample].set_index('signal_date')
                for _,trade in t[t.signal_date.notna()].iterrows():
                    if name in ['bills','buy_hold']:expected=0. if name=='bills' else 1.
                    else:
                        row=sf.loc[trade.signal_date]
                        assert row.quote_date<trade.signal_date and (trade.signal_date-row.quote_date).days<=5
                        group=max((p for p in ['always_gold','momentum','momentum_policy'] if name.startswith(p+'_')),key=len)
                        source=name[len(group)+1:]
                        score={'always_gold':1.,'momentum':row.M,'momentum_policy':(row.M+row.F)/2}[group]
                        expected=min(1,score*.16/row[source])
                    np.testing.assert_allclose(trade.target,expected,atol=1e-12)
    assert counts==85
    for file,code in [('strategy_comparison_receipt.json','strategy_comparison.py'),('implied_sizing_receipt.json','implied_sizing_study.py')]:
        receipt=json.loads((OUT/file).read_text())
        assert hashlib.sha256((ROOT/code).read_bytes()).hexdigest()==receipt['code_sha256']
    for filename in ['strategy_comparison_addendum.json','implied_sizing_addendum.json']:
        plan=json.loads((ROOT/filename).read_text())
        assert hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()==plan['original_protocol_sha256']
        for path,digest in plan['input_hashes'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
    record=dict(verified_utc=dt.datetime.now(dt.timezone.utc).isoformat(),all_checks_passed=True,
                independently_reconstructed_portfolios=counts,monthly_observations_reconciled=months,
                all_gold_cash_cost_and_exposure_paths_reconciled=True,all_trade_targets_reconciled=True,
                all_trade_execution_dates_lagged=True,original_inputs_and_protocol_unchanged=True,
                cash_excess_sharpe_reported_undefined=True)
    (OUT/'strategy_comparison_verification.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()
