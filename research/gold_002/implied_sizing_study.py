"""Matched economic comparison of historical and implied volatility sizing."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import numpy as np
import pandas as pd
from data_audit import legacy,licensed_series
from trading_study import extra_metrics,performance_intervals

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'


def main():
    plan=json.loads((ROOT/'implied_sizing_addendum.json').read_text())
    assert hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()==plan['original_protocol_sha256']
    for path,digest in plan['input_hashes'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
    iv=pd.read_csv(ROOT/'raw/tenor_implied/tenor_normalized.csv',index_col=0,parse_dates=True)[['iv3','iv6']]
    gvz=pd.read_csv(ROOT/'raw/implied_volatility/gvz_normalized.csv',index_col=0,parse_dates=True).gvz/100
    common=iv.join(gvz.rename('gvz')).dropna().loc['2008-08-01':]
    inputs,_=legacy.load_inputs()
    spot=licensed_series('gold_spot_daily','BID');spot=spot.loc[spot.index.weekday<5]
    records=[];ledgers=[];trades=[];monthly=[];signals=[];intervals=[]
    for asset,price in [('spot',spot),('gld',inputs['gld'])]:
        features=pd.read_csv(ROOT/f'audit/features_{asset}.csv',index_col=0,parse_dates=True).loc[:'2025-09-30']
        features['signal_date']=pd.to_datetime(features.signal_date)
        left=pd.DataFrame({'signal_month':features.index,'signal_date':features.signal_date})
        merged=pd.merge_asof(left.sort_values('signal_date'),common.reset_index(names='quote_date').sort_values('quote_date'),
                             left_on='signal_date',right_on='quote_date',direction='backward',allow_exact_matches=False,
                             tolerance=pd.Timedelta(days=5)).set_index('signal_month')
        f=features.join(merged[['quote_date','iv3','iv6','gvz']]).dropna(subset=['iv3','iv6','gvz','M','F'])
        rv=price.pct_change().ewm(com=60,adjust=False,min_periods=63).std(bias=False)*np.sqrt(252)
        f['historical_ewma']=rv.reindex(pd.DatetimeIndex(f.quote_date),method='ffill').to_numpy()
        f=f.dropna(subset=['historical_ewma'])
        assert (np.diff(f.index.to_period('M').asi8)==1).all() and (f.quote_date<f.signal_date).all()
        start=(f.index[0].to_period('M')+1).to_timestamp();end=pd.Timestamp('2025-10-31')
        participation={'always_gold':pd.Series(1.,index=f.index),'momentum':f.M,'momentum_policy':(f.M+f.F)/2}
        targets={f'{p}_{v}':(score*.16/f[v]).clip(0,1) for p,score in participation.items() for v in plan['sources']}
        targets.update(buy_hold=pd.Series(1.,index=f.index),bills=pd.Series(0.,index=f.index))
        runs={}
        for name,w in targets.items():
            run=legacy.simulate(price,inputs['rf'],w,f.signal_date,start,end,cost_bps=5,buy_hold=name=='buy_hold')
            metrics=extra_metrics(run,inputs['rf'],price.resample('ME').last().pct_change())
            if name=='bills':metrics['sharpe']=np.nan;metrics['sortino']=np.nan
            source='benchmark';group=name
            if name not in ['buy_hold','bills']:
                group=max((p for p in participation if name.startswith(p+'_')),key=len)
                source=name[len(group)+1:]
            records.append(dict(asset=asset,strategy=name,participation=group,risk_source=source,risk_budget=.16,cost_bps=5,**metrics))
            d=run.daily.copy();d['asset']=asset;d['strategy']=name;ledgers.append(d.reset_index(names='date'))
            t=run.trades.copy();t['asset']=asset;t['strategy']=name;trades.append(t)
            monthly.extend(dict(asset=asset,strategy=name,date=str(date.date()),return_value=float(value)) for date,value in run.monthly.items())
            runs[name]=run
        signal=f[['signal_date','quote_date','M','F','historical_ewma','gvz','iv3','iv6']].copy();signal['asset']=asset
        signals.append(signal.reset_index())
        for name in targets:
            if name in ['buy_hold','bills']:continue
            intervals.append(dict(asset=asset,strategy=name,benchmark='buy_hold',
                                  **performance_intervals(runs[name].monthly,runs['buy_hold'].monthly,inputs['rf'])))
        for group in participation:
            benchmark=group+'_historical_ewma'
            for source in ['gvz','iv3','iv6']:
                name=group+'_'+source
                intervals.append(dict(asset=asset,strategy=name,benchmark=benchmark,
                                      **performance_intervals(runs[name].monthly,runs[benchmark].monthly,inputs['rf'])))
        print('Implied sizing comparison complete',asset,len(f),'signals',len(targets),'portfolios',flush=True)
    pd.DataFrame(records).to_csv(OUT/'implied_sizing_performance.csv',index=False)
    pd.concat(ledgers,ignore_index=True).to_csv(OUT/'implied_sizing_ledgers.csv.gz',index=False,compression='gzip')
    pd.concat(trades,ignore_index=True).to_csv(OUT/'implied_sizing_trades.csv.gz',index=False,compression='gzip')
    pd.DataFrame(monthly).to_csv(OUT/'implied_sizing_returns.csv.gz',index=False,compression='gzip')
    pd.concat(signals,ignore_index=True).to_csv(OUT/'implied_sizing_signals.csv',index=False)
    pd.DataFrame(intervals).to_csv(OUT/'implied_sizing_intervals.csv',index=False)
    result=dict(completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),classification=plan['classification'],
                performance_rows=len(records),portfolios_per_asset=14,all_quotes_strictly_prior=True,
                original_protocol_unchanged=True,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                plan_sha256=hashlib.sha256((ROOT/'implied_sizing_addendum.json').read_bytes()).hexdigest())
    (OUT/'implied_sizing_receipt.json').write_text(json.dumps(result,indent=2))
    print(pd.DataFrame(records)[['asset','strategy','cagr','sharpe','max_drawdown']].to_string(index=False))


if __name__=='__main__':main()
