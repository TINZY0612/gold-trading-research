"""Independent library checks of the complete pair and full-model family."""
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
from scipy.stats import chi2


def main():
    out=ROOT/'analysis';plan=json.loads((ROOT/'pair_completion_addendum.json').read_text())
    results=pd.read_csv(out/'complete_joint_tests.csv')
    assert len(results)==126
    for _,group in results.groupby(['asset','hac_lags']):np.testing.assert_allclose(group.p_joint_holm21,multipletests(group.p_joint,method='holm')[1],atol=1e-12)
    for _,group in results[results.hac_lags==12].groupby('asset'):np.testing.assert_allclose(group.p_joint_boot_holm21,multipletests(group.p_joint_boot,method='holm')[1],atol=1e-12)
    count=0
    for asset in ['gld','spot']:
        f=pd.read_csv(out/f'joint_observations_{asset}.csv',index_col=0,parse_dates=True)
        names=['momentum','iv_log','rv_log','policy'];z=(f[names]-f[names].iloc[:120].mean())/f[names].iloc[:120].std(ddof=1)
        for _,row in results[results.asset==asset].iterrows():
            if row.model_id in plan['added_models']:columns=plan['added_models'][row.model_id]
            else:
                columns=['momentum','iv_log' if row.volatility_definition=='implied_gvz' else 'rv_log']
                if row.model=='momentum_volatility_policy':columns+=['policy']
            fit=sm.OLS(f[f'y{int(row.horizon)}'],sm.add_constant(z[columns])).fit()
            beta=fit.params.to_numpy()[1:];cov=cov_hac(fit,nlags=int(row.hac_lags),use_correction=False)[1:,1:]
            w=beta@np.linalg.solve(cov,beta)
            np.testing.assert_allclose(row.joint_wald,w,rtol=1e-9,atol=1e-10)
            np.testing.assert_allclose(row.p_joint,chi2.sf(w,len(columns)),atol=1e-11);count+=1
    for path,digest in plan['input_hashes'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
    receipt=json.loads((out/'pair_completion_receipt.json').read_text())
    assert hashlib.sha256((ROOT/'pair_completion_study.py').read_bytes()).hexdigest()==receipt['code_sha256']
    record=dict(verified_utc=dt.datetime.now(dt.timezone.utc).isoformat(),all_checks_passed=True,
                independently_reconciled_regressions=count,all_expanded_holm_adjustments_reconciled=True,
                original_input_hashes_unchanged=True)
    (out/'pair_completion_verification.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()
