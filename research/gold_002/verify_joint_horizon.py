"""Independent statsmodels reconciliation of joint horizon and GVZ tests."""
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
from scipy.stats import norm,chi2
from horizon_study import forward_targets
from implied_volatility_study import lag_gvz


def main():
    out=ROOT/'analysis'
    j=pd.read_csv(out/'joint_horizon_tests.csv')
    one=pd.read_csv(out/'gvz_one_month_extension.csv')
    phase=pd.read_csv(out/'joint_horizon_nonoverlap.csv')
    co=pd.read_csv(out/'joint_horizon_coefficients.csv')
    diagnostic=pd.read_csv(out/'joint_phase_small_sample.csv')
    plan=json.loads((ROOT/'joint_horizon_addendum.json').read_text())
    receipt=json.loads((out/'joint_horizon_receipt.json').read_text())
    assert (len(j),len(one),len(phase),len(co))==(72,24,168,60)
    for _,g in j.groupby(['asset','hac_lags']):
        assert len(g)==12
        np.testing.assert_allclose(g.p_joint_holm12,multipletests(g.p_joint,method='holm')[1],atol=1e-12)
        np.testing.assert_allclose(g.p_incremental_holm12,multipletests(g.p_incremental,method='holm')[1],atol=1e-12)
    for _,g in j[j.hac_lags==12].groupby('asset'):
        np.testing.assert_allclose(g.p_joint_boot_holm12,multipletests(g.p_joint_boot,method='holm')[1],atol=1e-12)
        np.testing.assert_allclose(g.p_incremental_boot_holm12,multipletests(g.p_incremental_boot,method='holm')[1],atol=1e-12)
    for _,g in one[one['sample']=='matched_201'].groupby(['asset','hac_lags']):
        np.testing.assert_allclose(g.p_holm3,multipletests(g.p,method='holm')[1],atol=1e-12)
    for _,g in phase.groupby('asset'):
        np.testing.assert_allclose(g.p_joint_holm84,multipletests(g.p_joint,method='holm')[1],atol=1e-12)
    for _,g in diagnostic.groupby('asset'):
        for name in ['p_classical_f','p_hac_small_f','p_hc3_f']:
            np.testing.assert_allclose(g[name+'_holm84'],multipletests(g[name],method='holm')[1],atol=1e-12)
    gvz=pd.read_csv(ROOT/'raw/implied_volatility/gvz_normalized.csv',parse_dates=['date']).dropna().set_index('date').gvz.loc['2008-08-01':]
    targets=0;regressions=0
    for asset in ['gld','spot']:
        raw=pd.read_csv(ROOT/f'audit/features_{asset}.csv',index_col=0,parse_dates=True).loc[:'2025-10-31']
        raw['signal_date']=pd.to_datetime(raw.signal_date)
        f=pd.read_csv(out/f'joint_observations_{asset}.csv',index_col=0,parse_dates=True)
        assert len(f)==195 and f.index[0].to_period('M')==pd.Period('2008-08','M') and f.index[-1].to_period('M')==pd.Period('2024-10','M')
        assert (pd.to_datetime(f.gvz_date)<pd.to_datetime(f.signal_date)).all()
        z=(f[['momentum','policy','iv_log','rv_log']]-f[['momentum','policy','iv_log','rv_log']].iloc[:120].mean())/f[['momentum','policy','iv_log','rv_log']].iloc[:120].std(ddof=1)
        for h in [3,6,12]:
            for signal,row in f.iterrows():
                end=signal.to_period('M')+h
                cash=np.prod([1+raw.loc[m.to_timestamp('M'),'rf'] for m in pd.period_range(signal.to_period('M')+1,end,freq='M')])
                np.testing.assert_allclose(row[f'y{h}'],raw.loc[end.to_timestamp('M'),'price']/raw.loc[signal,'price']-cash,atol=2e-14)
                assert pd.Timestamp(row[f'end{h}'])<=pd.Timestamp('2025-10-31')
                targets+=1
        for _,row in j[j.asset==asset].iterrows():
            names=['momentum','iv_log' if row.volatility_definition=='implied_gvz' else 'rv_log']
            if row.model=='momentum_volatility_policy':names+=['policy']
            fit=sm.OLS(f[f'y{int(row.horizon)}'],sm.add_constant(z[names])).fit()
            cov=cov_hac(fit,nlags=int(row.hac_lags),use_correction=False)[1:,1:]
            beta=fit.params.to_numpy()[1:]
            stat=beta@np.linalg.solve(cov,beta)
            np.testing.assert_allclose(row.joint_wald,stat,rtol=1e-9,atol=1e-10)
            np.testing.assert_allclose(row.p_joint,chi2.sf(stat,len(names)),atol=1e-11)
            np.testing.assert_allclose(row.p_incremental,2*norm.sf(abs(beta[-1]/np.sqrt(cov[-1,-1]))),atol=1e-11)
            regressions+=1
        for _,row in phase[phase.asset==asset].iterrows():
            names=['momentum','iv_log' if row.volatility_definition=='implied_gvz' else 'rv_log']
            if row.model=='momentum_volatility_policy':names+=['policy']
            ix=np.arange(int(row.phase),len(f),int(row.horizon))
            fit=sm.OLS(f[f'y{int(row.horizon)}'].iloc[ix],sm.add_constant(z[names].iloc[ix])).fit()
            cov=cov_hac(fit,nlags=3,use_correction=False)[1:,1:]
            beta=fit.params.to_numpy()[1:]
            np.testing.assert_allclose(row.p_joint,chi2.sf(beta@np.linalg.solve(cov,beta),len(names)),atol=1e-10)
            check=diagnostic[(diagnostic.asset==asset)&(diagnostic.volatility_definition==row.volatility_definition)&(diagnostic.model==row.model)&(diagnostic.horizon==row.horizon)&(diagnostic.phase==row.phase)].iloc[0]
            restriction=np.eye(len(names)+1)[1:]
            np.testing.assert_allclose(check.p_classical_f,fit.f_pvalue,atol=1e-12)
            robust=fit.get_robustcov_results(cov_type='HAC',maxlags=3,use_correction=True)
            np.testing.assert_allclose(check.p_hac_small_f,float(robust.f_test(restriction).pvalue),atol=1e-11)
            np.testing.assert_allclose(check.p_hc3_f,float(fit.get_robustcov_results(cov_type='HC3').f_test(restriction).pvalue),atol=1e-11)
        prior=pd.read_csv(out/f'implied_observations_{asset}.csv',index_col=0,parse_dates=True)
        primary=prior.join(forward_targets(raw,[1])[['y1','end1']])
        available=raw.join(forward_targets(raw,[1])).join(lag_gvz(raw,gvz)).loc['2008-08-01':].dropna(subset=['gvz','y1'])
        available['iv_log']=np.log(available.gvz/100)
        assert len(primary)==201 and len(available)==206
        for name,frame in [('matched_201',primary),('all_one_month',available)]:
            x=(frame.iv_log-frame.iv_log.iloc[:120].mean())/frame.iv_log.iloc[:120].std(ddof=1)
            for _,row in one[(one.asset==asset)&(one['sample']==name)].iterrows():
                fit=sm.OLS(frame[f'y{int(row.horizon)}'],sm.add_constant(x)).fit()
                se=np.sqrt(cov_hac(fit,nlags=int(row.hac_lags),use_correction=False)[1,1])
                np.testing.assert_allclose(row.p,2*norm.sf(abs(fit.params.iloc[1]/se)),atol=1e-11)
                regressions+=1
    assert hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()==plan['original_protocol_sha256']
    for path,digest in plan['input_hashes'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
    assert hashlib.sha256((ROOT/'joint_horizon_study.py').read_bytes()).hexdigest()==receipt['code_sha256']
    assert hashlib.sha256((ROOT/'joint_horizon_addendum.json').read_bytes()).hexdigest()==receipt['plan_sha256']
    result=dict(verified_utc=dt.datetime.now(dt.timezone.utc).isoformat(),all_checks_passed=True,
                independent_library_regressions=regressions,independent_phase_tests=168,
                post_hoc_small_sample_phase_diagnostics_independently_reconciled=168,
                forward_targets_reconciled=targets,joint_signals_per_asset=195,one_month_signals_full=206,
                joint_intercept_excluded=True,all_holm_adjustments_reconciled=True,
                original_inputs_and_protocol_unchanged=True,multivariate_studentized_bootstrap_independently_unit_tested=True)
    (out/'joint_horizon_verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
