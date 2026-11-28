"""Descriptive partitions of the existing continuous backtests, without refitting."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import numpy as np
import pandas as pd
from data_audit import legacy

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'


def segment_metrics(monthly, daily_nav, rf, first, last):
    first,last=pd.Period(first,'M'),pd.Period(last,'M')
    selected=monthly.loc[(monthly.index.to_period('M')>=first)&(monthly.index.to_period('M')<=last)]
    assert len(selected)==last.ordinal-first.ordinal+1
    cash=rf.reindex(selected.index.to_period('M')).to_numpy()
    excess=selected.to_numpy()-cash
    start=first.to_timestamp()
    previous=daily_nav.index[daily_nav.index<start][-1]
    daily=daily_nav.loc[previous:last.to_timestamp('M')]
    wealth=daily/daily.iloc[0]
    compound=float(np.prod(1+selected.to_numpy()))
    np.testing.assert_allclose(compound,wealth.iloc[-1],rtol=1e-10,atol=1e-11)
    return dict(first_target=str(first),last_target=str(last),months=len(selected),
                cagr=float(np.expm1(np.log(compound)*12/len(selected))),
                annual_vol=float(selected.std(ddof=1)*np.sqrt(12)),
                sharpe=float(np.sqrt(12)*excess.mean()/excess.std(ddof=1)),
                max_drawdown=float((wealth/wealth.cummax()-1).min()),
                cumulative_return=compound-1,positive_months=int((selected>0).sum()))


def main():
    plan=json.loads((ROOT/'subperiod_addendum.json').read_text())
    assert hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()==plan['original_protocol_sha256']
    rf,_=legacy.load_rf()
    records=[]
    for sample,key in [('spot_release_verified','primary_blocks'),('gld','gld_blocks'),('spot_long','long_blocks')]:
        monthly=pd.read_csv(OUT/f'trading_returns_{sample}.csv',index_col=0,parse_dates=True)
        for rule in plan['strategy_ids']:
            nav=pd.read_csv(OUT/f'ledger_{sample}_{rule}.csv',index_col=0,parse_dates=True).nav
            products=[]
            for first,last in plan[key]:
                row=segment_metrics(monthly[rule],nav,rf,first,last)
                records.append(dict(sample=sample,strategy=rule,risk_budget=.16,cost_bps=5,**row))
                products.append(1+row['cumulative_return'])
            np.testing.assert_allclose(np.prod(products),nav.iloc[-1]/nav.iloc[0],rtol=1e-10,atol=1e-11)
    result=pd.DataFrame(records)
    assert len(result)==44
    result.to_csv(OUT/'subperiod_performance.csv',index=False)
    receipt=dict(completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),classification=plan['classification'],
                 rows=len(result),all_segments_reconcile_to_daily_nav=True,
                 segment_products_reconcile_to_full_sample=True,parameters_refitted=False,
                 boundary_reentry_costs_added=False,original_protocol_unchanged=True,
                 plan_sha256=hashlib.sha256((ROOT/'subperiod_addendum.json').read_bytes()).hexdigest(),
                 code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'subperiod_receipt.json').write_text(json.dumps(receipt,indent=2))
    print(result.loc[(result['sample']=='spot_release_verified')&result.strategy.isin(['buy_hold','momentum_vol','video_rule']),
                     ['strategy','first_target','last_target','months','sharpe','cagr','max_drawdown']].to_string(index=False))
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
