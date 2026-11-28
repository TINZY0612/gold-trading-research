"""Complete trading presentation using frozen forecasts and original rule dates."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import numpy as np
import pandas as pd
from data_audit import legacy,licensed_series
from trading_study import extra_metrics,performance_intervals
from subperiod_study import segment_metrics

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'
FACTORS=['momentum','volatility','policy','reserves','inflation']
RULES=['momentum_only','vol_only','policy_only','momentum_policy','momentum_vol','policy_vol','video_rule']
COMBINED=['historical_mean','equal_combination','joint_ols','ridge','training_selected']
ORDER=['individual_'+f for f in FACTORS]+RULES+COMBINED+['buy_hold','bills']
LABELS={'individual_momentum':'Momentum forecast','individual_volatility':'Volatility forecast',
        'individual_policy':'Policy forecast','individual_reserves':'Official reserves forecast','individual_inflation':'Inflation forecast',
        'momentum_only':'Momentum rule','vol_only':'Volatility sizing','policy_only':'Policy rule',
        'momentum_policy':'Momentum and policy','momentum_vol':'Momentum and volatility',
        'policy_vol':'Policy and volatility','video_rule':'Momentum policy and volatility',
        'historical_mean':'Historical mean forecast','equal_combination':'Equal forecast combination',
        'joint_ols':'Joint OLS forecast','ridge':'Ridge forecast','training_selected':'Training selected forecast',
        'buy_hold':'Buy and hold','bills':'Treasury bills'}


def target_weights(features,forecast,budget=.16):
    size=(budget/forecast.vol).clip(upper=1)
    result={name:size.where(forecast[name]>0,0) for name in ['individual_'+f for f in FACTORS]+COMBINED}
    m=features.M.reindex(forecast.index);f=features.F.reindex(forecast.index)
    result.update(momentum_only=m,policy_only=f,momentum_policy=(m+f)/2,vol_only=size,
                  momentum_vol=(m*budget/forecast.vol).clip(0,1),
                  policy_vol=(f*budget/forecast.vol).clip(0,1),
                  video_rule=((m+f)/2*budget/forecast.vol).clip(0,1),
                  buy_hold=pd.Series(1.,index=forecast.index),bills=pd.Series(0.,index=forecast.index))
    assert set(result)==set(ORDER)
    assert all(s.between(0,1).all() for s in result.values())
    return result


def main():
    plan=json.loads((ROOT/'strategy_comparison_addendum.json').read_text())
    assert hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()==plan['original_protocol_sha256']
    for path,digest in plan['input_hashes'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
    blocks=json.loads((ROOT/'subperiod_addendum.json').read_text())
    inputs,_=legacy.load_inputs()
    spot=licensed_series('gold_spot_daily','BID');spot=spot.loc[spot.index.weekday<5]
    old=pd.read_csv(OUT/'trading_summary.csv')
    old=old[(old.risk_budget==.16)&(old.cost_bps==5)].set_index(['sample','strategy'])
    rows=[];ledgers=[];trades=[];returns=[];partitions=[];intervals=[];rankings=[]
    reconciled=0
    for sample in plan['samples']:
        f=pd.read_csv(OUT/f'forecasts_{sample}.csv',index_col=0,parse_dates=True)
        f['signal_date']=pd.to_datetime(f.signal_date)
        assert (pd.to_datetime(f.last_training_outcome)<=f.signal_date).all()
        feature=pd.read_csv(ROOT/('audit/features_gld.csv' if sample=='gld' else 'audit/features_spot.csv'),index_col=0,parse_dates=True)
        price=inputs['gld'] if sample=='gld' else spot
        start=pd.Period(f.target_month.iloc[0],'M').to_timestamp()
        end=pd.Period(f.target_month.iloc[-1],'M').to_timestamp('M')
        gold_returns=price.resample('ME').last().pct_change()
        weights=target_weights(feature,f)
        runs={}
        key={'spot_release_verified':'primary_blocks','gld':'gld_blocks','spot_long':'long_blocks'}[sample]
        for name in ORDER:
            run=legacy.simulate(price,inputs['rf'],weights[name],f.signal_date,start,end,cost_bps=5,buy_hold=name=='buy_hold')
            metrics=extra_metrics(run,inputs['rf'],gold_returns)
            excess=run.monthly.to_numpy()-inputs['rf'].reindex(run.monthly.index.to_period('M')).to_numpy()
            if excess.std(ddof=1)<1e-12:metrics.update(sharpe=np.nan,sortino=np.nan)
            rows.append(dict(sample=sample,strategy=name,label=LABELS[name],risk_budget=.16,cost_bps=5,**metrics))
            if (sample,name) in old.index:
                previous=old.loc[(sample,name)]
                for field in ['cagr','annual_vol','sharpe','max_drawdown','final_wealth','annual_turnover']:
                    np.testing.assert_allclose(metrics[field],previous[field],rtol=1e-10,atol=1e-11)
                reconciled+=1
            runs[name]=run
            daily=run.daily.copy();daily['sample']=sample;daily['strategy']=name
            ledgers.append(daily.reset_index(names='date'))
            trade=run.trades.copy();trade['sample']=sample;trade['strategy']=name;trades.append(trade)
            returns.extend(dict(sample=sample,strategy=name,date=str(t.date()),return_value=float(v)) for t,v in run.monthly.items())
            products=[]
            for first,last in blocks[key]:
                part=segment_metrics(run.monthly,run.daily.nav,inputs['rf'],first,last)
                if name=='bills':part['sharpe']=np.nan
                partitions.append(dict(sample=sample,strategy=name,**part));products.append(1+part['cumulative_return'])
            np.testing.assert_allclose(np.prod(products),run.daily.nav.iloc[-1],rtol=1e-10,atol=1e-11)
        sample_rows=pd.DataFrame([r for r in rows if r['sample']==sample])
        ranking=sample_rows[sample_rows.strategy!='bills'].sort_values(['sharpe','cagr','strategy'],ascending=[False,False,True])
        rankings.append(dict(sample=sample,historical_sharpe_winner=ranking.strategy.iloc[0],
                             label=ranking.label.iloc[0],sharpe=float(ranking.sharpe.iloc[0]),
                             cagr=float(ranking.cagr.iloc[0]),max_drawdown=float(ranking.max_drawdown.iloc[0])))
        for name in ORDER:
            if name in ['buy_hold','bills']:continue
            intervals.append(dict(sample=sample,strategy=name,benchmark='buy_hold',
                                  **performance_intervals(runs[name].monthly,runs['buy_hold'].monthly,inputs['rf'])))
        print('Strategy presentation completed',sample,len(runs),'strategies',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'strategy_comparison.csv',index=False)
    pd.concat(ledgers,ignore_index=True).to_csv(OUT/'strategy_ledgers.csv.gz',index=False,compression='gzip')
    pd.concat(trades,ignore_index=True).to_csv(OUT/'strategy_trades.csv.gz',index=False,compression='gzip')
    pd.DataFrame(returns).to_csv(OUT/'strategy_monthly_returns.csv.gz',index=False,compression='gzip')
    pd.DataFrame(partitions).to_csv(OUT/'strategy_subperiods.csv',index=False)
    pd.DataFrame(intervals).to_csv(OUT/'strategy_intervals.csv',index=False)
    catalog=[dict(id=name,label=LABELS[name],category='individual_forecast' if name.startswith('individual_') else
                  'rule' if name in RULES else 'combined_forecast' if name in COMBINED else 'benchmark') for name in ORDER]
    (OUT/'strategy_catalogue.json').write_text(json.dumps(catalog,indent=2))
    receipt=dict(completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),classification=plan['classification'],
                 strategies_per_sample=len(ORDER),samples=3,performance_rows=len(rows),subperiod_rows=len(partitions),
                 prior_performance_rows_reconciled=reconciled,rankings=rankings,
                 all_forecast_information_dates_checked=True,all_segment_products_reconciled=True,
                 original_protocol_and_input_hashes_unchanged=True,
                 code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 plan_sha256=hashlib.sha256((ROOT/'strategy_comparison_addendum.json').read_bytes()).hexdigest())
    (OUT/'strategy_comparison_receipt.json').write_text(json.dumps(receipt,indent=2))
    print(pd.DataFrame(rows).query("sample=='spot_release_verified'")[['label','cagr','sharpe','max_drawdown']].to_string(index=False))
    print(json.dumps(rankings,indent=2))


if __name__=='__main__':main()
