"""Independent numerical reconciliation of duration-matched tenor IV tests."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.deps'))
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_hac
from statsmodels.stats.multitest import multipletests
from scipy.stats import norm
from data_audit import legacy,licensed_series


def main():
    out=ROOT/'analysis';cutoff=pd.Timestamp('2025-10-31')
    results=pd.read_csv(out/'tenor_horizon_tests.csv')
    phases=pd.read_csv(out/'tenor_horizon_nonoverlap.csv')
    plan=json.loads((ROOT/'tenor_horizon_addendum.json').read_text())
    receipt=json.loads((out/'tenor_horizon_receipt.json').read_text())
    source=pd.read_csv(ROOT/'raw/tenor_implied/tenor_normalized.csv',index_col=0,parse_dates=True)
    valid=source.dropna(subset=['iv3','iv6'])
    assert (len(results),len(phases))==(36,18)
    for _,group in results.groupby(['asset','endpoint','hac_lags']):
        np.testing.assert_allclose(group.p_holm2,multipletests(group.p,method='holm')[1],atol=1e-12)
    for _,group in results[results.hac_lags==12].groupby(['asset','endpoint']):
        np.testing.assert_allclose(group.p_boot_holm2,multipletests(group.p_boot,method='holm')[1],atol=1e-12)
    for _,group in phases.groupby('asset'):
        np.testing.assert_allclose(group.p_holm9,multipletests(group.p,method='holm')[1],atol=1e-12)
    inputs,_=legacy.load_inputs()
    spot=licensed_series('gold_spot_daily','BID');spot=spot.loc[spot.index.weekday<5]
    targets=0;regressions=0
    for asset,price in [('spot',spot),('gld',inputs['gld'])]:
        price=price.loc[:cutoff]
        f=pd.read_csv(out/f'tenor_observations_{asset}.csv',index_col=0,parse_dates=True)
        raw=pd.read_csv(ROOT/f'audit/features_{asset}.csv',index_col=0,parse_dates=True)
        assert len(f)==214 and f.index[0].to_period('M')==pd.Period('2007-07','M') and f.index[-1].to_period('M')==pd.Period('2025-04','M')
        periods=price.index.to_period('M')
        counts=pd.Series(periods).value_counts()
        rf=raw.rf.copy();rf.index=rf.index.to_period('M')
        daily_gross=pd.Series(np.power(1+rf.reindex(periods).to_numpy(),1/counts.reindex(periods).to_numpy()),index=price.index)
        for _,row in f.iterrows():
            start=pd.Timestamp(row.signal_date);q=pd.Timestamp(row.quote_date)
            assert q<start and (start-q).days<=5
            assert q==valid.index[valid.index<start][-1]
            assert str(q.date()) not in plan['source_exclusions']
            for h in [3,6]:
                np.testing.assert_allclose(row[f'iv{h}'],valid.loc[q,f'iv{h}'],atol=1e-14)
                for spec in ['calendar_date','month_end','quote_anchored']:
                    if spec=='calendar_date':scheduled=start+pd.DateOffset(months=h)
                    elif spec=='quote_anchored':scheduled=q+pd.DateOffset(months=h)
                    else:
                        target_month=start.to_period('M')+h
                        scheduled=price.index[price.index.to_period('M')==target_month][-1]
                    assert scheduled<=cutoff
                    end=price.index[price.index<=scheduled][-1]
                    assert pd.Timestamp(row[f'end_{spec}_{h}'])==end
                    assert pd.Timestamp(row[f'scheduled_{spec}_{h}'])==scheduled
                    cash=daily_gross.loc[(daily_gross.index>start)&(daily_gross.index<=end)].prod()-1
                    gold=price.loc[end]/price.loc[start]-1
                    np.testing.assert_allclose(row[f'cash_return_{spec}_{h}'],cash,atol=2e-12)
                    np.testing.assert_allclose(row[f'gold_return_{spec}_{h}'],gold,atol=2e-12)
                    np.testing.assert_allclose(row[f'excess_{spec}_{h}'],gold-cash,atol=2e-12)
                    targets+=1
        for _,row in results[results.asset==asset].iterrows():
            h=int(row.horizon);spec=row.endpoint
            x=(f[f'iv_log_{h}']-f[f'iv_log_{h}'].iloc[:120].mean())/f[f'iv_log_{h}'].iloc[:120].std(ddof=1)
            fit=sm.OLS(f[f'excess_{spec}_{h}'],sm.add_constant(x)).fit()
            se=np.sqrt(cov_hac(fit,nlags=int(row.hac_lags),use_correction=False)[1,1])
            np.testing.assert_allclose(row.effect,fit.params.iloc[1],atol=1e-11)
            np.testing.assert_allclose(row.se,se,atol=1e-11)
            np.testing.assert_allclose(row.p,2*norm.sf(abs(fit.params.iloc[1]/se)),atol=1e-11)
            regressions+=1
        for _,row in phases[phases.asset==asset].iterrows():
            h=int(row.horizon);ix=np.arange(int(row.phase),len(f),h)
            x=(f[f'iv_log_{h}']-f[f'iv_log_{h}'].iloc[:120].mean())/f[f'iv_log_{h}'].iloc[:120].std(ddof=1)
            fit=sm.OLS(f[f'excess_calendar_date_{h}'].iloc[ix],sm.add_constant(x.iloc[ix])).fit()
            se=np.sqrt(cov_hac(fit,nlags=3,use_correction=False)[1,1])
            np.testing.assert_allclose(row.p,2*norm.sf(abs(fit.params.iloc[1]/se)),atol=1e-11)
            starts=pd.to_datetime(f.signal_date.iloc[ix]).to_numpy()
            ends=pd.to_datetime(f[f'end_calendar_date_{h}'].iloc[ix]).to_numpy()
            assert (starts[1:]>=ends[:-1]).all()
    assert hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()==plan['original_protocol_sha256']
    for path,digest in plan['source_hashes'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
    assert hashlib.sha256((ROOT/'tenor_horizon_study.py').read_bytes()).hexdigest()==receipt['code_sha256']
    assert hashlib.sha256((ROOT/'tenor_horizon_addendum.json').read_bytes()).hexdigest()==receipt['plan_sha256']
    result=dict(verified_utc=dt.datetime.now(dt.timezone.utc).isoformat(),all_checks_passed=True,
                independent_library_regressions=regressions,independent_phase_tests=18,
                dated_gold_cash_targets_independently_reconciled=targets,signals_per_asset=214,
                all_endpoint_definitions_reconciled=True,strictly_prior_clean_quotes_verified=True,
                source_anomalies_not_used_in_signal_sample=True,all_holm_adjustments_reconciled=True,
                original_protocol_and_frozen_inputs_unchanged=True)
    (out/'tenor_horizon_verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
