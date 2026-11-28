"""Dated univariate GVZ and joint predictor tests at requested horizons."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import numpy as np
import pandas as pd
from horizon_study import forward_targets,boot_slopes
from implied_volatility_study import lag_gvz
from statistical_methods import ols,holm,wald,circular_indices

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'
HORIZONS=[3,6,12]


def prepare_joint_frame(raw,prior):
    raw=raw.loc[:'2025-10-31'].copy()
    targets=forward_targets(raw,HORIZONS)
    keep=prior[['iv_log','rv_log','gvz_date','rv_date']]
    frame=raw.join(targets).join(keep).loc['2008-08-01':]
    frame=frame.dropna(subset=['momentum','policy','iv_log','rv_log','y3','y6','y12'])
    assert (np.diff(frame.index.to_period('M').asi8)==1).all()
    assert (pd.to_datetime(frame.gvz_date)<pd.to_datetime(frame.signal_date)).all()
    return frame


def bootstrap_wald_statistics(x,y,index,beta,lags=12,chunk=500):
    """Refit all slopes and HAC covariance in every paired circular draw.

    Slope-only covariance uses centred regressors, the Frisch Waugh equivalent
    of fitting an unpenalised intercept in each bootstrap sample.
    """
    results=[]
    for start in range(0,len(index),chunk):
        ix=index[start:start+chunk]
        xb=x[ix];yb=y[ix]
        xc=xb-xb.mean(axis=1,keepdims=True)
        yc=yb-yb.mean(axis=1,keepdims=True)
        xx=np.einsum('bni,bnj->bij',xc,xc)
        bread=np.linalg.inv(xx)
        slopes=np.einsum('bij,bj->bi',bread,np.einsum('bni,bn->bi',xc,yc))
        residual=yc-np.einsum('bni,bi->bn',xc,slopes)
        score=xc*residual[:,:,None]
        meat=np.einsum('bni,bnj->bij',score,score)
        for k in range(1,lags+1):
            cross=np.einsum('bni,bnj->bij',score[:,k:,:],score[:,:-k,:])
            meat+=(1-k/(lags+1))*(cross+cross.transpose(0,2,1))
        cov=bread@meat@bread
        diff=slopes-beta
        assert np.linalg.eigvalsh(cov).min()>0
        joint=np.einsum('bi,bij,bj->b',diff,np.linalg.inv(cov),diff)
        last=diff[:,-1]**2/cov[:,-1,-1]
        results.append(np.column_stack([joint,last]))
    return np.concatenate(results)


def bootstrap_p(statistics,observed):
    return float((1+np.count_nonzero(statistics>=observed))/(len(statistics)+1))


def main():
    plan=json.loads((ROOT/'joint_horizon_addendum.json').read_text())
    assert hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()==plan['original_protocol_sha256']
    for path,digest in plan['input_hashes'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
    gvz=pd.read_csv(ROOT/'raw/implied_volatility/gvz_normalized.csv',parse_dates=['date']).dropna().set_index('date').gvz
    gvz=gvz.loc['2008-08-01':]
    one=[];joint=[];coefficient=[];phase=[];samples=[]
    old=pd.read_csv(OUT/'implied_volatility_results.csv')
    for asset in ['gld','spot']:
        raw=pd.read_csv(ROOT/f'audit/features_{asset}.csv',index_col=0,parse_dates=True).loc[:'2025-10-31']
        raw['signal_date']=pd.to_datetime(raw.signal_date)
        prior=pd.read_csv(OUT/f'implied_observations_{asset}.csv',index_col=0,parse_dates=True)
        primary=prior.join(forward_targets(raw,[1])[['y1','end1']])
        all_one=raw.join(forward_targets(raw,[1])).join(lag_gvz(raw,gvz)).loc['2008-08-01':].dropna(subset=['gvz','y1'])
        all_one['iv_log']=np.log(all_one.gvz/100)
        for name,f in [('matched_201',primary),('all_one_month',all_one)]:
            hlist=[1,3,6] if name=='matched_201' else [1]
            x=((f.iv_log-f.iv_log.iloc[:120].mean())/f.iv_log.iloc[:120].std(ddof=1)).to_numpy()
            index=circular_indices(len(f),reps=4999,block=24,seed=20261122)
            for h in hlist:
                y=f[f'y{h}'].to_numpy()
                for lag in [12,6,24]:
                    fit=ols(y,x,lags=lag)
                    b,se=float(fit['beta'][1]),float(fit['se'][1])
                    row=dict(asset=asset,sample=name,horizon=h,n=len(f),hac_lags=lag,effect=b,se=se,
                             p=float(fit['p'][1]),first_signal=str(pd.Timestamp(f.signal_date.iloc[0]).date()),
                             last_signal=str(pd.Timestamp(f.signal_date.iloc[-1]).date()))
                    if lag==12:row.update(boot_slopes(x,y,index,b,se))
                    one.append(row)
                    if name=='matched_201' and h in [3,6]:
                        previous=old[(old.asset==asset)&(old.horizon==h)&(old.model=='gvz_only')&(old.hac_lags==lag)].iloc[0]
                        np.testing.assert_allclose(previous.p,row['p'],atol=1e-12)
        frame=prepare_joint_frame(raw,prior)
        columns=['momentum','iv_log','rv_log','policy']
        z=(frame[columns]-frame[columns].iloc[:120].mean())/frame[columns].iloc[:120].std(ddof=1)
        frame[['signal_date','momentum','policy','iv_log','rv_log','gvz_date','rv_date']+[f'y{h}' for h in HORIZONS]+[f'end{h}' for h in HORIZONS]].to_csv(OUT/f'joint_observations_{asset}.csv',index_label='signal_month')
        index=circular_indices(len(frame),reps=4999,block=24,seed=20261122)
        samples.append(dict(asset=asset,n=len(frame),first_signal=str(frame.signal_date.iloc[0].date()),
                            last_signal=str(frame.signal_date.iloc[-1].date()),last_twelve_month_outcome=str(pd.Timestamp(frame.end12.iloc[-1]).date())))
        for v,col in [('implied_gvz','iv_log'),('historical_ewma','rv_log')]:
            for model,names in [('momentum_volatility',['momentum',col]),('momentum_volatility_policy',['momentum',col,'policy'])]:
                x=z[names].to_numpy()
                for h in HORIZONS:
                    y=frame[f'y{h}'].to_numpy()
                    for lag in [12,24,36]:
                        fit=ols(y,x,lags=lag)
                        jw,jp,jdf=wald(fit,list(range(1,len(names)+1)))
                        iw,ip,idf=wald(fit,[len(names)])
                        row=dict(asset=asset,volatility_definition=v,model=model,horizon=h,n=len(frame),hac_lags=lag,
                                 joint_wald=jw,joint_df=jdf,p_joint=jp,incremental_wald=iw,p_incremental=ip,
                                 addition='volatility_to_momentum' if len(names)==2 else 'policy_to_momentum_volatility',
                                 r_squared=1-fit['rss']/np.sum((y-y.mean())**2))
                        if lag==12:
                            stats=bootstrap_wald_statistics(x,y,index,fit['beta'][1:])
                            row.update(p_joint_boot=bootstrap_p(stats[:,0],jw),p_incremental_boot=bootstrap_p(stats[:,1],iw),bootstrap_draws=4999,block_months=24)
                        joint.append(row)
                        if lag==12:
                            for j,predictor in enumerate(names,1):
                                coefficient.append(dict(asset=asset,volatility_definition=v,model=model,horizon=h,predictor=predictor,
                                                        n=len(frame),effect=float(fit['beta'][j]),se=float(fit['se'][j]),p_descriptive=float(fit['p'][j])))
                    for offset in range(h):
                        ix=np.arange(offset,len(frame),h)
                        fit=ols(y[ix],x[ix],lags=3)
                        w,pv,df=wald(fit,list(range(1,len(names)+1)))
                        phase.append(dict(asset=asset,volatility_definition=v,model=model,horizon=h,phase=offset,n=len(ix),wald=w,df=df,p_joint=pv))
                print('Joint models completed',asset,v,model,len(frame),'signals',flush=True)
    ones=pd.DataFrame(one)
    for _,g in ones[ones['sample']=='matched_201'].groupby(['asset','hac_lags']):
        ones.loc[g.index,'p_holm3']=holm(g.p)
    for _,g in ones[(ones['sample']=='matched_201')&(ones.hac_lags==12)].groupby('asset'):
        ones.loc[g.index,'p_boot_holm3']=holm(g.p_boot)
    j=pd.DataFrame(joint)
    for _,g in j.groupby(['asset','hac_lags']):
        assert len(g)==12
        j.loc[g.index,'p_joint_holm12']=holm(g.p_joint)
        j.loc[g.index,'p_incremental_holm12']=holm(g.p_incremental)
    for _,g in j[j.hac_lags==12].groupby('asset'):
        j.loc[g.index,'p_joint_boot_holm12']=holm(g.p_joint_boot)
        j.loc[g.index,'p_incremental_boot_holm12']=holm(g.p_incremental_boot)
    phases=pd.DataFrame(phase)
    for _,g in phases.groupby('asset'):
        assert len(g)==84
        phases.loc[g.index,'p_joint_holm84']=holm(g.p_joint)
    ones.to_csv(OUT/'gvz_one_month_extension.csv',index=False)
    j.to_csv(OUT/'joint_horizon_tests.csv',index=False)
    pd.DataFrame(coefficient).to_csv(OUT/'joint_horizon_coefficients.csv',index=False)
    phases.to_csv(OUT/'joint_horizon_nonoverlap.csv',index=False)
    receipt=dict(completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),classification=plan['classification'],samples=samples,
                 one_month_rows=len(ones),joint_rows=len(j),nonoverlap_rows=len(phases),
                 original_protocol_unchanged=True,original_gvz_horizon_estimates_reconciled=True,
                 code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 plan_sha256=hashlib.sha256((ROOT/'joint_horizon_addendum.json').read_bytes()).hexdigest())
    (OUT/'joint_horizon_receipt.json').write_text(json.dumps(receipt,indent=2))
    print(ones[(ones.asset=='gld')&(ones.hac_lags==12)][['sample','horizon','n','p','p_holm3','p_boot']].to_string(index=False))
    print(j[(j.asset=='gld')&(j.hac_lags==12)][['volatility_definition','model','horizon','n','p_joint','p_joint_holm12','p_incremental','p_incremental_holm12','p_joint_boot']].to_string(index=False))


if __name__=='__main__':main()
