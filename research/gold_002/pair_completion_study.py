"""Complete all two-factor pair tests while retaining original joint results."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import numpy as np
import pandas as pd
from statistical_methods import ols,wald,holm,circular_indices
from joint_horizon_study import bootstrap_wald_statistics,bootstrap_p
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'


def main():
    plan=json.loads((ROOT/'pair_completion_addendum.json').read_text())
    for path,digest in plan['input_hashes'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
    original=pd.read_csv(OUT/'joint_horizon_tests.csv')
    base=original[['asset','volatility_definition','model','horizon','n','hac_lags','joint_wald','joint_df','p_joint','p_joint_boot']].copy()
    base['model_id']=base.model+'_'+base.volatility_definition
    rows=[]
    for asset in plan['assets']:
        f=pd.read_csv(OUT/f'joint_observations_{asset}.csv',index_col=0,parse_dates=True)
        names=['momentum','iv_log','rv_log','policy']
        z=(f[names]-f[names].iloc[:120].mean())/f[names].iloc[:120].std(ddof=1)
        ix=circular_indices(len(f),reps=4999,block=24,seed=20261122)
        for model,cols in plan['added_models'].items():
            for h in plan['horizons']:
                x=z[cols].to_numpy();y=f[f'y{h}'].to_numpy()
                for lag in [12,24,36]:
                    fit=ols(y,x,lags=lag);w,pv,df=wald(fit,[1,2])
                    row=dict(asset=asset,model_id=model,volatility_definition='shared' if model=='momentum_policy' else 'implied_gvz' if model=='policy_gvz' else 'historical_ewma',
                             model=model,horizon=h,n=len(f),hac_lags=lag,joint_wald=w,joint_df=df,p_joint=pv)
                    if lag==12:
                        statistics=bootstrap_wald_statistics(x,y,ix,fit['beta'][1:])
                        row['p_joint_boot']=bootstrap_p(statistics[:,0],w)
                    rows.append(row)
            print('Pair tests completed',asset,model,flush=True)
    result=pd.concat([base,pd.DataFrame(rows)],ignore_index=True)
    for _,group in result.groupby(['asset','hac_lags']):
        assert len(group)==21
        result.loc[group.index,'p_joint_holm21']=holm(group.p_joint)
    for _,group in result[result.hac_lags==12].groupby('asset'):
        result.loc[group.index,'p_joint_boot_holm21']=holm(group.p_joint_boot)
    result.to_csv(OUT/'complete_joint_tests.csv',index=False)
    receipt=dict(completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),classification=plan['classification'],
                 total_rows=len(result),added_regressions=len(rows),family_size=21,original_joint_estimates_preserved=True,
                 code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 plan_sha256=hashlib.sha256((ROOT/'pair_completion_addendum.json').read_bytes()).hexdigest())
    (OUT/'pair_completion_receipt.json').write_text(json.dumps(receipt,indent=2))
    print(result[(result.asset=='gld')&(result.hac_lags==12)][['model_id','horizon','p_joint','p_joint_holm21','p_joint_boot']].to_string(index=False))


if __name__=='__main__':main()
