"""Small, explicit statistical primitives with independent library checks."""
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.deps'))
from scipy.stats import norm, chi2

def holm(values):
    p=np.asarray(values,dtype=float)
    order=np.argsort(p)
    out=np.empty(len(p))
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return out

def ols(y,x,lags=6,intercept=True):
    y=np.asarray(y,dtype=float)
    x=np.asarray(x,dtype=float)
    if x.ndim==1:x=x[:,None]
    if intercept:x=np.column_stack([np.ones(len(y)),x])
    assert np.isfinite(x).all() and np.isfinite(y).all()
    bread=np.linalg.pinv(x.T@x)
    beta=np.linalg.lstsq(x,y,rcond=None)[0]
    residual=y-x@beta
    scores=x*residual[:,None]
    meat=scores.T@scores
    for k in range(1,min(lags,len(y)-1)+1):
        cross=scores[k:].T@scores[:-k]
        meat+=(1-k/(lags+1))*(cross+cross.T)
    cov=bread@meat@bread
    se=np.sqrt(np.maximum(0,np.diag(cov)))
    z=np.divide(beta,se,out=np.full_like(beta,np.nan),where=se>0)
    return dict(beta=beta,cov=cov,se=se,p=2*norm.sf(abs(z)),residual=residual,x=x,
                fitted=x@beta,rss=float(residual@residual),n=len(y),rank=np.linalg.matrix_rank(x))

def wald(result,columns):
    beta=result['beta'][columns]
    cov=result['cov'][np.ix_(columns,columns)]
    rank=np.linalg.matrix_rank(cov)
    statistic=float(beta@np.linalg.pinv(cov)@beta)
    return statistic,float(chi2.sf(statistic,rank)),rank

def circular_indices(n,reps=2000,block=12,seed=20261121):
    rng=np.random.default_rng(seed)
    starts=rng.integers(0,n,(reps,int(np.ceil(n/block))))
    return ((starts[...,None]+np.arange(block))%n).reshape(reps,-1)[:,:n]

def paired_mean_test(d,reps=2000,block=12):
    d=np.asarray(d,dtype=float)
    ix=circular_indices(len(d),reps,block)
    centered=(d-d.mean())[ix].mean(axis=1)
    return dict(mean=float(d.mean()),p_one_sided=float((1+(centered>=d.mean()).sum())/(reps+1)),
                ci95_low=float(d.mean()-np.quantile(centered,.975)),ci95_high=float(d.mean()-np.quantile(centered,.025)),
                n=len(d),bootstrap_draws=reps,block_months=block)

def equivalence(beta,se,bound):
    p=max(norm.sf((beta+bound)/se),norm.cdf((beta-bound)/se))
    critical=norm.ppf(.95)
    power=max(0.,float(norm.cdf(bound/se-critical)-norm.cdf(-bound/se+critical)))
    return dict(p_tost=float(p),ci90_low=float(beta-critical*se),ci90_high=float(beta+critical*se),
                smallest_bound_unadjusted=float(abs(beta)+critical*se),
                smallest_bound_bonferroni_two=float(abs(beta)+norm.ppf(.975)*se),
                approximate_power_at_zero=power)
