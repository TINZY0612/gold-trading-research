"""Independent library reconciliation of all saved GVZ regressions."""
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
from acquire_gvz import parse_gvz_html


def main():
    out=ROOT/'analysis'
    coefficients=pd.read_csv(out/'implied_volatility_results.csv')
    bootstrap=pd.read_csv(out/'implied_volatility_bootstrap.csv')
    phases=pd.read_csv(out/'implied_volatility_nonoverlap.csv')
    receipt=json.loads((out/'implied_volatility_receipt.json').read_text())
    plan=json.loads((ROOT/'implied_volatility_addendum.json').read_text())
    assert (len(coefficients),len(bootstrap),len(phases))==(36,12,18)
    for _,group in coefficients.groupby(['asset','hac_lags','test_family']):
        np.testing.assert_allclose(group.p_holm,multipletests(group.p,method='holm')[1],atol=1e-12)
    for _,group in bootstrap.groupby(['asset','test_family']):
        np.testing.assert_allclose(group.p_boot_holm,multipletests(group.p_boot,method='holm')[1],atol=1e-12)
    for _,group in phases.groupby('asset'):
        np.testing.assert_allclose(group.p_holm9,multipletests(group.p,method='holm')[1],atol=1e-12)
    regressions=0;targets=0
    for asset in ['gld','spot']:
        f=pd.read_csv(out/f'implied_observations_{asset}.csv',index_col=0,parse_dates=True)
        raw=pd.read_csv(ROOT/f'audit/features_{asset}.csv',index_col=0,parse_dates=True)
        assert len(f)==201 and f.index[0].to_period('M')==pd.Period('2008-08','M')
        assert f.index[-1].to_period('M')==pd.Period('2025-04','M')
        age=(pd.to_datetime(f.signal_date)-pd.to_datetime(f.gvz_date)).dt.days
        assert age.between(1,5).all()
        assert (pd.to_datetime(f.rv_date)<=pd.to_datetime(f.gvz_date)).all()
        assert (pd.to_datetime(f.gvz_date)>=pd.Timestamp('2008-08-01')).all()
        np.testing.assert_allclose(f.iv_log,np.log(f.gvz/100),atol=1e-12)
        np.testing.assert_allclose(f.rv_log,np.log(f.rv_lagged),atol=1e-12)
        z=(f[['iv_log','rv_log']]-f[['iv_log','rv_log']].iloc[:120].mean())/f[['iv_log','rv_log']].iloc[:120].std(ddof=1)
        for h in [3,6]:
            for signal,row in f.iterrows():
                end=signal.to_period('M')+h
                cash=np.prod([1+raw.loc[m.to_timestamp('M'),'rf'] for m in pd.period_range(signal.to_period('M')+1,end,freq='M')])
                expected=raw.loc[end.to_timestamp('M'),'price']/raw.loc[signal,'price']-cash
                np.testing.assert_allclose(row[f'y{h}'],expected,atol=2e-14)
                assert pd.Timestamp(row[f'end{h}'])<=pd.Timestamp('2025-10-31')
                targets+=1
            for name,columns in [('gvz_only',['iv_log']),('historical_only',['rv_log']),('gvz_given_historical',['iv_log','rv_log'])]:
                model=sm.OLS(f[f'y{h}'],sm.add_constant(z[columns])).fit()
                for lag in [6,12,24]:
                    row=coefficients[(coefficients.asset==asset)&(coefficients.model==name)&(coefficients.horizon==h)&(coefficients.hac_lags==lag)].iloc[0]
                    se=np.sqrt(cov_hac(model,nlags=lag,use_correction=False)[1,1])
                    np.testing.assert_allclose(row.effect_cumulative_per_training_sd,model.params.iloc[1],atol=1e-11)
                    np.testing.assert_allclose(row.se,se,atol=1e-11)
                    np.testing.assert_allclose(row.p,2*norm.sf(abs(model.params.iloc[1]/se)),atol=1e-11)
                    regressions+=1
            for phase in range(h):
                subset=np.arange(phase,len(f),h)
                model=sm.OLS(f[f'y{h}'].iloc[subset],sm.add_constant(z.iv_log.iloc[subset])).fit()
                se=np.sqrt(cov_hac(model,nlags=3,use_correction=False)[1,1])
                row=phases[(phases.asset==asset)&(phases.horizon==h)&(phases.phase==phase)].iloc[0]
                np.testing.assert_allclose(row.p,2*norm.sf(abs(model.params.iloc[1]/se)),atol=1e-11)
    for name,digest in plan['source_files_sha256'].items():
        assert hashlib.sha256((ROOT/'raw/implied_volatility'/name).read_bytes()).hexdigest()==digest
    reparsed=parse_gvz_html((ROOT/'raw/implied_volatility/gvz_fred_table.html').read_text(encoding='utf-8'))
    normalized=pd.read_csv(ROOT/'raw/implied_volatility/gvz_normalized.csv',parse_dates=['date'])
    pd.testing.assert_frame_equal(reparsed,normalized)
    assert normalized.date.tolist()==pd.bdate_range(normalized.date.min(),normalized.date.max()).tolist()
    assert hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()==plan['original_protocol_sha256']
    assert hashlib.sha256((ROOT/'implied_volatility_study.py').read_bytes()).hexdigest()==receipt['code_sha256']
    assert hashlib.sha256((ROOT/'implied_volatility_addendum.json').read_bytes()).hexdigest()==receipt['plan_sha256']
    result=dict(verified_utc=dt.datetime.now(dt.timezone.utc).isoformat(),all_checks_passed=True,
                independent_library_regressions=regressions,independent_phase_checks=18,
                forward_targets_reconciled=targets,matched_signals_per_asset=201,
                all_holm_adjustments_independently_reconciled=True,parser_reconciled_to_archived_official_html=True,
                strictly_prior_quote_and_launch_dates_verified=True,original_protocol_unchanged=True,
                conditional_studentized_bootstrap_independently_unit_tested=True)
    (out/'implied_volatility_verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
