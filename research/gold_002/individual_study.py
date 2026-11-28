"""Phase2 individual signal inference and prespecified stability diagnostics."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import numpy as np
import pandas as pd
from statistical_methods import ols,holm,equivalence,wald,norm

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'
FAMILIES=['momentum','volatility','policy','reserves','inflation']

def protocol_check():
    protocol=json.loads((ROOT/'protocol.json').read_text())
    receipt=json.loads((ROOT/'audit/protocol_freeze_receipt.json').read_text())
    assert hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()==receipt['protocol_sha256']
    return protocol

def sample_frames():
    spot=pd.read_csv(ROOT/'audit/features_spot.csv',index_col=0,parse_dates=True)
    gld=pd.read_csv(ROOT/'audit/features_gld.csv',index_col=0,parse_dates=True)
    public=pd.read_csv(ROOT/'audit/features_spot_public.csv',index_col=0,parse_dates=True)
    for f in (spot,gld,public):
        f['signal_date']=pd.to_datetime(f.signal_date)
        f['target_observed']=pd.to_datetime(f.target_observed)
    return dict(spot_long=spot.loc['1976-12-31':].dropna(subset=FAMILIES+['target']),
                spot_release_verified=spot.loc['1994-02-28':].dropna(subset=FAMILIES+['target']),
                gld=gld.loc['2004-12-31':].dropna(subset=FAMILIES+['target']),
                spot_public=public.loc['1976-12-31':].dropna(subset=FAMILIES+['target']))

def segmentation(y,x,min_segment=60,max_breaks=4,gaussian=False):
    y=np.asarray(y,dtype=float)
    x=np.asarray(x,dtype=float)
    if gaussian:x=np.ones((len(y),1))
    n,p=x.shape
    xx=np.concatenate([np.zeros((1,p,p)),np.cumsum(np.einsum('ni,nj->nij',x,x),axis=0)])
    xy=np.vstack([np.zeros((1,p)),np.cumsum(x*y[:,None],axis=0)])
    yy=np.r_[0,np.cumsum(y*y)]
    costs=np.full((n+1,n+1),np.inf)
    for end in range(min_segment,n+1):
        starts=np.arange(end-min_segment+1)
        a=xx[end]-xx[starts]
        b=xy[end]-xy[starts]
        coef=np.einsum('nij,nj->ni',np.linalg.pinv(a),b)
        rss=np.maximum(yy[end]-yy[starts]-np.einsum('ni,ni->n',b,coef),1e-14)
        costs[starts,end]=(end-starts)*np.log(rss/(end-starts)) if gaussian else rss
    dp=np.full((max_breaks+2,n+1),np.inf)
    prev=np.full_like(dp,-1,dtype=int)
    dp[0,0]=0
    candidates=[]
    for segments in range(1,max_breaks+2):
        for end in range(segments*min_segment,n+1):
            starts=np.arange((segments-1)*min_segment,end-min_segment+1)
            scores=dp[segments-1,starts]+costs[starts,end]
            best=np.argmin(scores)
            dp[segments,end]=scores[best]
            prev[segments,end]=starts[best]
        if np.isfinite(dp[segments,n]):
            bic=(dp[segments,n] if gaussian else n*np.log(dp[segments,n]/n)) + ((2 if gaussian else p)*segments+segments-1)*np.log(n)
            breaks=[];at=n
            for s in range(segments,1,-1):
                at=int(prev[s,at]);breaks.append(at)
            candidates.append(dict(break_count=segments-1,bic=float(bic),break_indices=sorted(breaks),objective=float(dp[segments,n])))
    return candidates,min(candidates,key=lambda r:r['bic'])

def unknown_break_test(y,x,reps=999):
    base=ols(y,x,intercept=False)
    n,p=x.shape
    lower=max(60,int(np.ceil(.15*n)))
    grid=range(lower,n-lower+1,3)
    rng=np.random.default_rng(20261121)
    rho=np.exp(-1/12)
    weights=np.empty((reps,n))
    weights[:,0]=rng.normal(size=reps)
    for j in range(1,n):weights[:,j]=rho*weights[:,j-1]+np.sqrt(1-rho*rho)*rng.normal(size=reps)
    boot=base['fitted'][None,:]+base['residual'][None,:]*weights
    maxima=np.zeros(reps)
    profile=[]
    for split in grid:
        post=(np.arange(n)>=split).astype(float)
        z=np.column_stack([x,x*post[:,None]])
        fit=ols(y,z,intercept=False)
        cols=list(range(p,2*p))
        stat,pv,rank=wald(fit,cols)
        # Fixed consistent HAC studentizer. Bootstrap distribution corrects the
        # search over candidate dates, unlike a pvalue at the winning date.
        contrast=np.linalg.pinv(z)[p:]
        v=boot@contrast.T
        inv=np.linalg.pinv(fit['cov'][p:,p:])
        draw=np.einsum('bi,ij,bj->b',v,inv,v)
        maxima=np.maximum(maxima,draw)
        profile.append(dict(split=split,wald=stat,unadjusted_fixed_date_p=pv,rank=rank))
    best=max(profile,key=lambda r:r['wald'])
    return profile,dict(max_wald=best['wald'],break_index=best['split'],
       bootstrap_p=float((1+(maxima>=best['wald']).sum())/(reps+1)),bootstrap_draws=reps,
       critical95=float(np.quantile(maxima,.95)),multiplier_persistence_months=12,
       studentizer='Observed unrestricted HAC6 covariance held fixed within bootstrap',
       interpretation='Exploratory reconstructed-data stability test, not exact Bai Perron critical values or a trading trigger')

def main():
    OUT.mkdir(exist_ok=True)
    protocol=protocol_check()
    frames=sample_frames()
    coefficients=[];tost=[];vifs=[];joint=[]
    for sample,f in frames.items():
        mu=f[FAMILIES].iloc[:120].mean()
        sd=f[FAMILIES].iloc[:120].std(ddof=1)
        z=(f[FAMILIES]-mu)/sd
        for lag in (6,3,12):
            local=[]
            for family in FAMILIES:
                fit=ols(f.target,z[family],lags=lag)
                beta,se=fit['beta'][1],fit['se'][1]
                row=dict(sample=sample,family=family,hac_lags=lag,n=len(f),first_target=f.target_month.iloc[0],last_target=f.target_month.iloc[-1],
                         effect_per_training_sd=float(beta),se=float(se),p=float(fit['p'][1]),ci95_low=float(beta-norm.ppf(.975)*se),
                         ci95_high=float(beta+norm.ppf(.975)*se),training_sd=float(sd[family]))
                local.append(row)
                if lag==6 and family in ('inflation','reserves'):
                    for bound in (.0005,.001,.002):
                        tost.append(dict(sample=sample,family=family,bound=bound,beta=float(beta),se=float(se),n=len(f),**equivalence(beta,se,bound)))
            for row,adj in zip(local,holm([r['p'] for r in local])):row['p_holm']=float(adj)
            coefficients.extend(local)
        fit=ols(f.target,z)
        for j,family in enumerate(['intercept']+FAMILIES):
            joint.append(dict(sample=sample,family=family,beta=float(fit['beta'][j]),se=float(fit['se'][j]),p=float(fit['p'][j])))
        for method in ('pearson','spearman'):
            f[FAMILIES].corr(method=method).to_csv(OUT/f'correlation_{sample}_{method}.csv')
        rolling=[]
        for i,a in enumerate(FAMILIES):
            for b in FAMILIES[i+1:]:
                rolling.append(f[a].rolling(60).corr(f[b]).rename(a+'__'+b))
        pd.concat(rolling,axis=1).to_csv(OUT/f'rolling_correlation_{sample}.csv',index_label='signal_month')
        for family in FAMILIES:
            y=z[family].to_numpy();others=z.drop(columns=family)
            fit=ols(y,others)
            r2=1-fit['rss']/np.sum((y-y.mean())**2)
            vifs.append(dict(sample=sample,family=family,vif=float(1/(1-r2))))
        print('Individual tests',sample,len(f),flush=True)
    eq=pd.DataFrame(tost)
    eq['p_tost_holm']=np.nan
    for _,group in eq.groupby(['sample','bound']):eq.loc[group.index,'p_tost_holm']=holm(group.p_tost)
    pd.DataFrame(coefficients).to_csv(OUT/'univariate_coefficients.csv',index=False)
    eq.to_csv(OUT/'equivalence_tests.csv',index=False)
    pd.DataFrame(joint).to_csv(OUT/'joint_coefficients.csv',index=False)
    pd.DataFrame(vifs).to_csv(OUT/'vif.csv',index=False)
    print('INDIVIDUAL_INFERENCE_COMPLETE',flush=True)
    f=frames['spot_long']
    z=(f[FAMILIES]-f[FAMILIES].iloc[:120].mean())/f[FAMILIES].iloc[:120].std()
    x=np.column_stack([np.ones(len(f)),z.to_numpy()])
    y=f.target.to_numpy()
    known=[]
    for candidate in protocol['regimes']['known_candidates']:
        post=(f.target_month>=candidate['first_new_target']).to_numpy(dtype=float)
        before=int((post==0).sum());after=int(post.sum())
        if min(before,after)<60:
            known.append(dict(date=candidate['first_new_target'],specification='insufficient_length',before=before,after=after,p=np.nan))
            continue
        specs=[('mean',y,np.column_stack([np.ones(len(f)),post]),[1]),
               ('log_variance',np.log(f.future_variance_proxy.to_numpy()),np.column_stack([np.ones(len(f)),post]),[1]),
               ('joint_predictive',y,np.column_stack([x,x*post[:,None]]),list(range(6,12)))]
        for name,response,design,cols in specs:
            fit=ols(response,design,intercept=False)
            stat,pv,rank=wald(fit,cols)
            known.append(dict(date=candidate['first_new_target'],specification=name,before=before,after=after,wald=stat,p=pv,df=rank))
    table=pd.DataFrame(known)
    good=table.p.notna();table.loc[good,'p_holm']=holm(table.loc[good,'p'])
    table.to_csv(OUT/'known_break_tests.csv',index=False)
    print('Known-date tests complete',flush=True)
    selections=[];bic_rows=[]
    for name,gaussian in [('joint_coefficients',False),('return_mean_variance',True)]:
        rows,best=segmentation(y,x,gaussian=gaussian)
        for row in rows:
            row['specification']=name
            row['break_dates']=[f.target_month.iloc[i] for i in row['break_indices']]
            bic_rows.append(row)
        selections.append(dict(specification=name,selected_breaks=best['break_count'],dates=[f.target_month.iloc[i] for i in best['break_indices']],bic=best['bic']))
    (OUT/'breakpoint_bic_candidates.json').write_text(json.dumps(bic_rows,indent=2))
    print('BIC segmentation complete',flush=True)
    profile,test=unknown_break_test(y,x)
    test['date']=f.target_month.iloc[test['break_index']]
    for row in profile:row['date']=f.target_month.iloc[row['split']]
    pd.DataFrame(profile).to_csv(OUT/'unknown_break_profile.csv',index=False)
    (OUT/'regime_summary.json').write_text(json.dumps(dict(bic_selections=selections,unknown_single_break=test),indent=2))
    receipt=dict(phase='INDIVIDUAL AND STABILITY TESTS',completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                 protocol_sha256=hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest(),code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'phase2_receipt.json').write_text(json.dumps(receipt,indent=2))
    print('PHASE2_COMPLETE',flush=True)

if __name__=='__main__':main()
