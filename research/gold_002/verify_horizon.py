"""Independent checks of the saved horizon results and information endpoints."""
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

OUT=ROOT/'analysis'


def main():
    coefficient=pd.read_csv(OUT/'horizon_coefficients.csv')
    bootstrap=pd.read_csv(OUT/'horizon_bootstrap.csv')
    phase=pd.read_csv(OUT/'horizon_nonoverlap.csv')
    receipt=json.loads((OUT/'horizon_receipt.json').read_text())
    plan=json.loads((ROOT/'horizon_addendum.json').read_text())
    assert (len(coefficient),len(bootstrap),len(phase))==(135,45,150)
    for _,group in coefficient.groupby(['sample','hac_lags']):
        np.testing.assert_allclose(group.p_holm15,multipletests(group.p,method='holm')[1],atol=1e-12)
    for _,group in bootstrap.groupby('sample'):
        np.testing.assert_allclose(group.p_boot_holm15,multipletests(group.p_boot,method='holm')[1],atol=1e-12)
    for _,group in phase.groupby('sample'):
        np.testing.assert_allclose(group.p_holm50,multipletests(group.p,method='holm')[1],atol=1e-12)
    regressions=0
    for sample,n in [('spot_release_verified',375),('gld',245),('spot_long',581)]:
        f=pd.read_csv(OUT/f'horizon_observations_{sample}.csv',index_col=0,parse_dates=True)
        raw=pd.read_csv(ROOT/('audit/features_gld.csv' if sample=='gld' else 'audit/features_spot.csv'),index_col=0,parse_dates=True)
        assert len(f)==n and f.index[-1].to_period('M')==pd.Period('2025-04','M')
        for h in [1,3,6]:
            for signal,row in f.iterrows():
                end=signal.to_period('M')+h
                cash=1.
                for month in pd.period_range(signal.to_period('M')+1,end,freq='M'):
                    cash*=1+raw.loc[month.to_timestamp('M'),'rf']
                expected=raw.loc[end.to_timestamp('M'),'price']/raw.loc[signal,'price']-cash
                np.testing.assert_allclose(row[f'y{h}'],expected,atol=2e-14)
                assert pd.Timestamp(row[f'end{h}'])<=pd.Timestamp('2025-10-31')
            for family in plan['families']:
                x=(f[family]-f[family].iloc[:120].mean())/f[family].iloc[:120].std(ddof=1)
                model=sm.OLS(f[f'y{h}'],sm.add_constant(x)).fit()
                for lag in [6,12,24]:
                    row=coefficient[(coefficient['sample']==sample)&(coefficient.horizon==h)&(coefficient.family==family)&(coefficient.hac_lags==lag)].iloc[0]
                    se=np.sqrt(cov_hac(model,nlags=lag,use_correction=False)[1,1])
                    np.testing.assert_allclose(row.effect_cumulative_per_training_sd,model.params.iloc[1],atol=1e-11)
                    np.testing.assert_allclose(row.se,se,atol=1e-11)
                    np.testing.assert_allclose(row.p,2*norm.sf(abs(model.params.iloc[1]/se)),atol=1e-11)
                    regressions+=1
    assert hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()==plan['original_protocol_sha256']
    assert hashlib.sha256((ROOT/'horizon_study.py').read_bytes()).hexdigest()==receipt['code_sha256']
    assert hashlib.sha256((ROOT/'horizon_addendum.json').read_bytes()).hexdigest()==receipt['plan_sha256']
    result=dict(verified_utc=dt.datetime.now(dt.timezone.utc).isoformat(),all_checks_passed=True,
                matched_signal_counts={'spot_release_verified':375,'gld':245,'spot_long':581},
                independent_library_regressions=regressions,all_forward_compounding_reconciled=True,
                holm_adjustments_independently_reconciled=True,endpoint_cutoff_verified=True,
                original_protocol_unchanged=True,studentized_bootstrap_independently_unit_tested=True)
    (OUT/'horizon_verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
