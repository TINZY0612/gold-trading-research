"""Post hoc calibration checks prompted by small nonoverlapping samples.

These do not replace the dated primary tests. Classical F assumes iid Gaussian
errors, while adjusted HAC and HC3 F reference laws are approximations.
"""
from pathlib import Path
import datetime as dt
import json
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.deps'))
import statsmodels.api as sm
from scipy.stats import f as f_distribution
from statsmodels.stats.multitest import multipletests


def main():
    out=ROOT/'analysis'
    plan=root_plan=ROOT/'phase_small_sample_addendum.json'
    if not plan.exists():
        plan.write_text(json.dumps(dict(created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            classification='Post hoc sensitivity after seeing 27 corrected HAC3 asymptotic phase tests below 0.05, all with 16 annual observations. Not a fresh preregistration.',
            tests='For all 168 phase rows, report conventional OLS F under iid Gaussian errors, HAC3 small sample n/(n-k) covariance adjustment with F(q,n-k) reference, and HC3 heteroskedasticity covariance with F(q,n-k) reference. Correct across 84 rows per asset separately for each diagnostic. No selection of a favourable method.'),indent=2))
    phases=pd.read_csv(out/'joint_horizon_nonoverlap.csv')
    rows=[]
    for asset in ['gld','spot']:
        data=pd.read_csv(out/f'joint_observations_{asset}.csv',index_col=0,parse_dates=True)
        names=['momentum','iv_log','rv_log','policy']
        z=(data[names]-data[names].iloc[:120].mean())/data[names].iloc[:120].std(ddof=1)
        for _,row in phases[phases.asset==asset].iterrows():
            predictors=['momentum','iv_log' if row.volatility_definition=='implied_gvz' else 'rv_log']
            if row.model=='momentum_volatility_policy':predictors+=['policy']
            ix=np.arange(int(row.phase),len(data),int(row.horizon))
            model=sm.OLS(data[f'y{int(row.horizon)}'].iloc[ix],sm.add_constant(z[predictors].iloc[ix])).fit()
            q=len(predictors);n=len(ix);k=q+1
            corrected=row.wald*(n-k)/n
            hc=model.get_robustcov_results(cov_type='HC3')
            beta=hc.params[1:];cov=hc.cov_params()[1:,1:]
            stat=beta@np.linalg.solve(cov,beta)
            rows.append(dict(**row.to_dict(),residual_df=n-k,
                             p_classical_f=float(model.f_pvalue),
                             p_hac_small_f=float(f_distribution.sf(corrected/q,q,n-k)),
                             p_hc3_f=float(f_distribution.sf(stat/q,q,n-k))))
    output=pd.DataFrame(rows)
    for _,group in output.groupby('asset'):
        for name in ['p_classical_f','p_hac_small_f','p_hc3_f']:
            output.loc[group.index,name+'_holm84']=multipletests(group[name],method='holm')[1]
    output.to_csv(out/'joint_phase_small_sample.csv',index=False)
    print(output.groupby('asset')[['p_joint_holm84','p_classical_f_holm84','p_hac_small_f_holm84','p_hc3_f_holm84']].min().to_string())
    print('Classical F requires iid Gaussian errors. HC3 does not correct serial correlation. None replaces primary HAC plus block tests.')


if __name__=='__main__':main()
