"""Optional attribution extension from the approved proposal, not a new forecast model."""
from pathlib import Path
import datetime as dt
import json
import re
import zipfile
import numpy as np
import pandas as pd
from data_audit import legacy,licensed_series
from statistical_methods import ols,norm

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'

def main():
    inputs,_=legacy.load_inputs()
    archive=zipfile.ZipFile(ROOT/'raw/fama_french_monthly.zip')
    text=archive.read(archive.namelist()[0]).decode()
    market={}
    for line in text.splitlines():
        if re.match(r'^\d{6},',line):
            a=line.split(',');market[pd.Period(a[0],freq='M')]=float(a[1])/100
    equity=pd.Series(market)
    treasury=inputs['ief'].resample('ME').last().pct_change()
    spot=licensed_series('gold_spot_daily','BID').resample('ME').last().pct_change()
    rows=[]
    for sample in ('spot_long','spot_release_verified','gld','recent_four_family'):
        returns=pd.read_csv(OUT/f'trading_returns_{sample}.csv',index_col=0,parse_dates=True)
        gold=inputs['gld'].resample('ME').last().pct_change() if sample=='gld' else spot
        index=returns.index
        rf=pd.Series(inputs['rf'].reindex(index.to_period('M')).to_numpy(),index=index)
        factors=pd.DataFrame(dict(gold=gold.reindex(index)-rf,market=equity.reindex(index.to_period('M')).to_numpy(),treasury=treasury.reindex(index)-rf),index=index)
        valid=factors.notna().all(axis=1)
        for name in returns:
            if name=='bills':continue
            y=returns.loc[valid,name]-rf.loc[valid]
            fit=ols(y,factors.loc[valid])
            rows.append(dict(sample=sample,strategy=name,n=len(y),first_month=str(y.index[0].date()),last_month=str(y.index[-1].date()),
              alpha_annual_arithmetic=float(12*fit['beta'][0]),se_annual=float(12*fit['se'][0]),p=float(fit['p'][0]),
              ci95_low=float(12*(fit['beta'][0]-norm.ppf(.975)*fit['se'][0])),ci95_high=float(12*(fit['beta'][0]+norm.ppf(.975)*fit['se'][0])),
              gold_beta=float(fit['beta'][1]),market_beta=float(fit['beta'][2]),treasury_beta=float(fit['beta'][3])))
    pd.DataFrame(rows).to_csv(OUT/'macro_alpha_secondary.csv',index=False)
    note=dict(added_utc=dt.datetime.now(dt.timezone.utc).isoformat(),classification='Secondary exploratory attribution from approved proposal, added after primary results',
       factors='Gold excess return, French US market excess return and IEF adjusted total return minus FrenchRF',
       limitation='IEF history limits the long-sample attribution window. These unadjusted descriptive alpha tests do not alter forecasting, feature selection or the primary conclusions.')
    (OUT/'secondary_attribution_note.json').write_text(json.dumps(note,indent=2))
    print('Secondary attribution rows',len(rows))

if __name__=='__main__':main()
