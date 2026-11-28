"""Reconcile saved economic outputs and record the exact files verified."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import numpy as np
import pandas as pd
from data_audit import legacy
from statistical_methods import ols

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'

def main():
    inputs,_=legacy.load_inputs()
    counts={};maxerr=0.
    for path in OUT.glob('ledger_*.csv'):
        f=pd.read_csv(path,index_col=0,parse_dates=True)
        suffix=path.name[len('ledger_'):]
        for sample in ['spot_release_verified','recent_four_family','spot_long','gld']:
            if suffix.startswith(sample+'_'):
                name=suffix[len(sample)+1:-4];break
        ret=pd.read_csv(OUT/f'trading_returns_{sample}.csv',index_col=0,parse_dates=True)[name]
        nav=f.nav.resample('ME').last();calc=nav.pct_change().iloc[1:];calc.iloc[0]=nav.iloc[1]-1
        error=float(np.max(np.abs(calc.to_numpy()-ret.to_numpy())))
        assert error<1e-12
        maxerr=max(maxerr,error)
        t=pd.read_csv(OUT/f'trades_{sample}_{name}.csv')
        valid=t.signal_date.notna()
        assert (pd.to_datetime(t.loc[valid,'execution_date'])>pd.to_datetime(t.loc[valid,'signal_date'])).all()
        np.testing.assert_allclose(t.nav_before-t.cost*t.nav_before,t.nav_after,rtol=1e-11,atol=1e-12)
        assert np.isfinite(f.nav).all() and (f.nav>0).all()
        counts[sample]=counts.get(sample,0)+1
    for path in OUT.glob('short_ledger_*.csv'):
        f=pd.read_csv(path,index_col=0,parse_dates=True)
        pnl=f.long_price+f.short_price+f.cash_interest-f.borrow_cost-f.long_trade_cost-f.short_trade_cost
        np.testing.assert_allclose(f.nav.diff().fillna(0),pnl,atol=1e-10,rtol=1e-8)
    summary=pd.read_csv(OUT/'trading_summary.csv')
    # Canonicalize all-cash identities after old subset runs. Fresh complete
    # execution applies this same numerical zero rule in extra_metrics.
    cash=summary.strategy.eq('bills')
    summary.loc[cash,['alpha_annual_arithmetic','alpha_se_annual','gold_beta','alpha_ci95_low','alpha_ci95_high']]=0.
    summary.loc[cash,'alpha_p']=np.nan
    summary.to_csv(OUT/'trading_summary.csv',index=False)
    assert len(summary)==4*4*3*11
    assert not summary[['sample','strategy','risk_budget','cost_bps']].duplicated().any()
    for sample in counts:
        returns=pd.read_csv(OUT/f'trading_returns_{sample}.csv',index_col=0,parse_dates=True)
        cash=inputs['rf'].reindex(returns.index.to_period('M')).to_numpy()
        for name in returns:
            y=returns[name].to_numpy();x=y-cash
            cagr=np.expm1(np.log1p(y).mean()*12)
            row=summary[(summary['sample']==sample)&(summary.strategy==name)&(summary.risk_budget==.16)&(summary.cost_bps==5)].iloc[0]
            np.testing.assert_allclose(row.cagr,cagr,rtol=1e-10,atol=1e-12)
            if name!='bills':np.testing.assert_allclose(row.sharpe,np.sqrt(12)*x.mean()/x.std(ddof=1),rtol=1e-10)
    forecast_counts={}
    for path in OUT.glob('forecasts_*.csv'):
        f=pd.read_csv(path)
        assert (pd.to_datetime(f.last_training_outcome)<=pd.to_datetime(f.signal_date)).all()
        assert (pd.to_datetime(f.target_observed)>pd.to_datetime(f.signal_date)).all()
        assert (f.training_n>=120).all()
        forecast_counts[path.stem]=len(f)
    receipt=dict(verified_utc=dt.datetime.now(dt.timezone.utc).isoformat(),long_ledgers=counts,
      short_ledgers=len(list(OUT.glob('short_ledger_*.csv'))),sensitivity_rows=len(summary),
      max_monthly_return_error=maxerr,forecast_rows=forecast_counts,all_checks_passed=True)
    paths=list(OUT.glob('*.csv'))+list(OUT.glob('*.json'))+list(ROOT.glob('*.py'))
    receipt['file_hashes']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.name!='verification_receipt.json'}
    (OUT/'verification_receipt.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps({k:v for k,v in receipt.items() if k!='file_hashes'},indent=2))

if __name__=='__main__':main()
