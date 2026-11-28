"""Retrospective 1, 3 and 6 month return predictability with matched signal dates."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import numpy as np
import pandas as pd
from statistical_methods import ols, holm, circular_indices, norm

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'
FAMILIES=['momentum','volatility','policy','reserves','inflation']
HORIZONS=[1,3,6]


def forward_targets(raw, horizons=HORIZONS):
    """Compound gold and cash independently over exactly the forward interval."""
    result=pd.DataFrame(index=raw.index)
    for h in horizons:
        future_cash=pd.concat([raw.rf.shift(-j) for j in range(1,h+1)],axis=1)
        cash=(1+future_cash).prod(axis=1,min_count=h)-1
        gold=raw.price.shift(-h)/raw.price-1
        result[f'y{h}']=gold-cash
        result[f'end{h}']=pd.to_datetime(raw.signal_date).shift(-h)
    return result


def matched_frame(raw, start, cutoff='2025-10'):
    raw=raw.loc[:pd.Period(cutoff,'M').to_timestamp('M')].copy()
    targets=forward_targets(raw)
    frame=raw.join(targets)
    frame=frame.loc[pd.Period(start,'M').to_timestamp():]
    frame=frame.dropna(subset=FAMILIES+[f'y{h}' for h in HORIZONS])
    assert len(frame)>=120
    assert (np.diff(frame.index.to_period('M').asi8)==1).all()
    return frame


def boot_slopes(x,y,index,beta,se,lags=12):
    """Studentized circular pairs bootstrap, vectorized over resampled rows."""
    xb=x[index]
    yb=y[index]
    centered=xb-xb.mean(axis=1,keepdims=True)
    denominator=np.sum(centered**2,axis=1)
    slopes=np.sum(centered*yb,axis=1)/denominator
    residual=yb-yb.mean(axis=1,keepdims=True)-slopes[:,None]*centered
    score=centered*residual
    meat=np.sum(score**2,axis=1)
    for k in range(1,lags+1):
        meat+=2*(1-k/(lags+1))*np.sum(score[:,k:]*score[:,:-k],axis=1)
    standard=np.sqrt(np.maximum(meat,0))/denominator
    valid=np.isfinite(standard)&(standard>0)
    assert valid.all()
    t=(slopes-beta)/standard
    observed=beta/se
    p=(1+np.count_nonzero(np.abs(t)>=abs(observed)))/(len(t)+1)
    return dict(p_boot=float(p),ci95_boot_low=float(beta-np.quantile(t,.975)*se),
                ci95_boot_high=float(beta-np.quantile(t,.025)*se),bootstrap_draws=len(t),block_months=24)


def main():
    plan=json.loads((ROOT/'horizon_addendum.json').read_text())
    assert hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()==plan['original_protocol_sha256']
    assert hashlib.sha256((ROOT/'audit/input_hashes.json').read_bytes()).hexdigest()==plan['input_manifest_sha256']
    coefficients=[];boot=[];phases=[];samples=[];bridges=[]
    original=pd.read_csv(OUT/'univariate_coefficients.csv')
    for sample,start in plan['sample_signal_starts'].items():
        source='gld' if sample=='gld' else 'spot'
        raw=pd.read_csv(ROOT/f'audit/features_{source}.csv',index_col=0,parse_dates=True)
        raw['signal_date']=pd.to_datetime(raw.signal_date)
        frame=matched_frame(raw,start)
        mu=frame[FAMILIES].iloc[:120].mean()
        sd=frame[FAMILIES].iloc[:120].std(ddof=1)
        scaled=(frame[FAMILIES]-mu)/sd
        assert (sd>0).all()
        for h in HORIZONS:
            assert (frame[f'end{h}']>frame.signal_date).all()
            assert frame[f'end{h}'].max()<=pd.Timestamp('2025-10-31')
        frame[['signal_date']+FAMILIES+[f'y{h}' for h in HORIZONS]+[f'end{h}' for h in HORIZONS]].to_csv(OUT/f'horizon_observations_{sample}.csv',index_label='signal_month')
        samples.append(dict(sample=sample,n=len(frame),first_signal=str(frame.signal_date.iloc[0].date()),
                            last_signal=str(frame.signal_date.iloc[-1].date()),
                            first_target_end={str(h):str(frame[f'end{h}'].iloc[0].date()) for h in HORIZONS},
                            last_target_end={str(h):str(frame[f'end{h}'].iloc[-1].date()) for h in HORIZONS},
                            predictor_lag1_autocorrelation={f:float(frame[f].autocorr()) for f in FAMILIES}))
        draws=circular_indices(len(frame),reps=4999,block=24,seed=20261122)
        for h in HORIZONS:
            y=frame[f'y{h}'].to_numpy()
            for family in FAMILIES:
                x=scaled[family].to_numpy()
                for lag in [12,6,24]:
                    fit=ols(y,x,lags=lag)
                    beta,se=float(fit['beta'][1]),float(fit['se'][1])
                    row=dict(sample=sample,horizon=h,family=family,hac_lags=lag,n=len(y),
                             first_signal=str(frame.signal_date.iloc[0].date()),last_signal=str(frame.signal_date.iloc[-1].date()),
                             effect_cumulative_per_training_sd=beta,se=se,p=float(fit['p'][1]),
                             ci95_low=beta-norm.ppf(.975)*se,ci95_high=beta+norm.ppf(.975)*se,training_sd=float(sd[family]))
                    coefficients.append(row)
                    if lag==12:
                        boot.append(dict(sample=sample,horizon=h,family=family,n=len(y),
                                         effect_cumulative_per_training_sd=beta,**boot_slopes(x,y,draws,beta,se)))
                for phase in range(h):
                    selected=np.arange(phase,len(frame),h)
                    fit=ols(y[selected],x[selected],lags=3)
                    phases.append(dict(sample=sample,horizon=h,family=family,phase=phase,n=len(selected),hac_lags=3,
                                       effect_cumulative_per_training_sd=float(fit['beta'][1]),
                                       se=float(fit['se'][1]),p=float(fit['p'][1])))
            print('Horizon completed',sample,h,'months',len(frame),'matched signals',flush=True)
        for family in FAMILIES:
            ref=original[(original['sample']==sample)&(original.family==family)&(original.hac_lags==12)].iloc[0]
            new=[r for r in coefficients if r['sample']==sample and r['family']==family and r['horizon']==1 and r['hac_lags']==12][0]
            bridges.append(dict(sample=sample,family=family,original_n=int(ref.n),matched_n=new['n'],
                                original_hac12_p=float(ref.p),matched_hac12_p=new['p'],
                                original_training_sd=float(ref.training_sd),matched_training_sd=float(sd[family])))
            np.testing.assert_allclose(ref.training_sd,sd[family],atol=1e-12)
    co=pd.DataFrame(coefficients)
    for _,group in co.groupby(['sample','hac_lags']):co.loc[group.index,'p_holm15']=holm(group.p)
    bs=pd.DataFrame(boot)
    for _,group in bs.groupby('sample'):bs.loc[group.index,'p_boot_holm15']=holm(group.p_boot)
    ph=pd.DataFrame(phases)
    for _,group in ph.groupby('sample'):ph.loc[group.index,'p_holm50']=holm(group.p)
    co.to_csv(OUT/'horizon_coefficients.csv',index=False)
    bs.to_csv(OUT/'horizon_bootstrap.csv',index=False)
    ph.to_csv(OUT/'horizon_nonoverlap.csv',index=False)
    pd.DataFrame(bridges).to_csv(OUT/'horizon_one_month_bridge.csv',index=False)
    receipt=dict(completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),classification=plan['classification'],
                 samples=samples,hac_rows=len(co),bootstrap_rows=len(bs),nonoverlap_rows=len(ph),
                 original_protocol_unchanged=True,original_predictor_scales_reconciled=True,
                 targets_fully_observed=True,identical_signal_dates_across_horizons=True,
                 code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 plan_sha256=hashlib.sha256((ROOT/'horizon_addendum.json').read_bytes()).hexdigest())
    (OUT/'horizon_receipt.json').write_text(json.dumps(receipt,indent=2))
    print(co[(co['sample']=='spot_release_verified')&(co.hac_lags==12)][['horizon','family','n','effect_cumulative_per_training_sd','p','p_holm15']].to_string(index=False))
    print(bs[bs['sample']=='spot_release_verified'][['horizon','family','p_boot','p_boot_holm15']].to_string(index=False))
    print('HORIZON_STUDY_COMPLETE',flush=True)


if __name__=='__main__':main()
