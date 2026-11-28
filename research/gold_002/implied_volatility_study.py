"""Options-implied GVZ return tests, separate from historical risk forecasting."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import numpy as np
import pandas as pd
from data_audit import legacy,licensed_series
from horizon_study import forward_targets,boot_slopes
from statistical_methods import ols,holm,circular_indices,norm

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'
MODELS=['gvz_only','historical_only','gvz_given_historical']


def lag_gvz(raw,gvz,max_days=5):
    left=pd.DataFrame({'signal_month':raw.index,'signal_date':pd.to_datetime(raw.signal_date)})
    right=pd.DataFrame({'gvz_date':gvz.index,'gvz':gvz.to_numpy()})
    joined=pd.merge_asof(left.sort_values('signal_date'),right.sort_values('gvz_date'),
                         left_on='signal_date',right_on='gvz_date',direction='backward',
                         allow_exact_matches=False,tolerance=pd.Timedelta(days=max_days))
    return joined.set_index('signal_month')[['gvz_date','gvz']]


def prepare_frame(raw,gvz,rv):
    raw=raw.loc[:'2025-10-31'].copy()
    targets=forward_targets(raw,[3,6])
    gvz=gvz.loc['2008-08-01':].dropna()
    frame=raw.join(targets).join(lag_gvz(raw,gvz)).loc['2008-08-01':]
    frame=frame.dropna(subset=['gvz','gvz_date','y3','y6'])
    position=rv.index.get_indexer(pd.DatetimeIndex(frame.gvz_date),method='ffill')
    assert (position>=0).all()
    frame['rv_date']=rv.index[position]
    frame['rv_lagged']=rv.to_numpy()[position]
    frame['gvz_decimal']=frame.gvz/100
    frame['iv_log']=np.log(frame.gvz_decimal)
    frame['rv_log']=np.log(frame.rv_lagged)
    frame=frame.dropna(subset=['iv_log','rv_log'])
    frame['gvz_age_days']=(pd.to_datetime(frame.signal_date)-frame.gvz_date).dt.days
    assert frame.gvz_age_days.between(1,5).all()
    assert (frame.rv_date<=frame.gvz_date).all()
    assert (np.diff(frame.index.to_period('M').asi8)==1).all()
    return frame


def bootstrap_partial(iv,rv,y,index,beta,se,lags=12):
    """Reestimate both slopes and the partial-slope studentizer in every draw."""
    a=iv[index];b=rv[index];outcome=y[index]
    a=a-a.mean(axis=1,keepdims=True);b=b-b.mean(axis=1,keepdims=True)
    c=outcome-outcome.mean(axis=1,keepdims=True)
    aa=np.sum(a*a,axis=1);bb=np.sum(b*b,axis=1);ab=np.sum(a*b,axis=1)
    ac=np.sum(a*c,axis=1);bc=np.sum(b*c,axis=1)
    denominator=aa*bb-ab*ab
    assert (denominator>0).all()
    slope_a=(ac*bb-bc*ab)/denominator
    slope_b=(bc*aa-ac*ab)/denominator
    residual=c-slope_a[:,None]*a-slope_b[:,None]*b
    partial=a-(ab/bb)[:,None]*b
    score=partial*residual
    meat=np.sum(score*score,axis=1)
    for k in range(1,lags+1):
        meat+=2*(1-k/(lags+1))*np.sum(score[:,k:]*score[:,:-k],axis=1)
    standard=np.sqrt(np.maximum(meat,0))/np.sum(partial*partial,axis=1)
    assert np.isfinite(standard).all() and (standard>0).all()
    statistic=(slope_a-beta)/standard
    pv=(1+np.count_nonzero(np.abs(statistic)>=abs(beta/se)))/(len(statistic)+1)
    return dict(p_boot=float(pv),ci95_boot_low=float(beta-np.quantile(statistic,.975)*se),
                ci95_boot_high=float(beta-np.quantile(statistic,.025)*se),bootstrap_draws=len(index),block_months=24)


def main():
    plan=json.loads((ROOT/'implied_volatility_addendum.json').read_text())
    assert hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()==plan['original_protocol_sha256']
    for name,digest in plan['source_files_sha256'].items():
        assert hashlib.sha256((ROOT/'raw/implied_volatility'/name).read_bytes()).hexdigest()==digest
    source=pd.read_csv(ROOT/'raw/implied_volatility/gvz_normalized.csv',parse_dates=['date'])
    gvz=source.dropna(subset=['gvz']).set_index('date').gvz
    assert not gvz.index.duplicated().any() and (gvz>0).all()
    inputs,_=legacy.load_inputs()
    spot=licensed_series('gold_spot_daily','BID');spot=spot.loc[spot.index.weekday<5]
    rows=[];boot=[];phases=[];samples=[]
    for asset,price in [('gld',inputs['gld']),('spot',spot)]:
        raw=pd.read_csv(ROOT/f'audit/features_{asset}.csv',index_col=0,parse_dates=True)
        raw['signal_date']=pd.to_datetime(raw.signal_date)
        rv=price.pct_change().ewm(com=60,adjust=False,min_periods=63).std(bias=False)*np.sqrt(252)
        frame=prepare_frame(raw,gvz,rv)
        frame[['signal_date','gvz_date','gvz','gvz_decimal','rv_date','rv_lagged','iv_log','rv_log','gvz_age_days','y3','y6','end3','end6']].to_csv(OUT/f'implied_observations_{asset}.csv',index_label='signal_month')
        z=(frame[['iv_log','rv_log']]-frame[['iv_log','rv_log']].iloc[:120].mean())/frame[['iv_log','rv_log']].iloc[:120].std(ddof=1)
        samples.append(dict(asset=asset,role='primary' if asset=='gld' else 'secondary',n=len(frame),
                            first_signal=str(frame.signal_date.iloc[0].date()),last_signal=str(frame.signal_date.iloc[-1].date()),
                            first_gvz_date=str(frame.gvz_date.iloc[0].date()),max_gvz_age_days=int(frame.gvz_age_days.max()),
                            implied_historical_log_correlation=float(frame.iv_log.corr(frame.rv_log)),
                            predictor_lag1_autocorrelation=float(frame.iv_log.autocorr()),
                            last_target3=str(frame.end3.iloc[-1].date()),last_target6=str(frame.end6.iloc[-1].date())))
        index=circular_indices(len(frame),reps=4999,block=24,seed=20261122)
        for h in [3,6]:
            y=frame[f'y{h}'].to_numpy()
            for model in MODELS:
                columns=['iv_log','rv_log'] if model=='gvz_given_historical' else ['iv_log' if model=='gvz_only' else 'rv_log']
                x=z[columns].to_numpy()
                for lag in [12,6,24]:
                    fit=ols(y,x,lags=lag)
                    beta=float(fit['beta'][1]);se=float(fit['se'][1])
                    family='two_gvz_horizons' if model=='gvz_only' else 'four_comparison_tests'
                    base=dict(asset=asset,asset_role='primary' if asset=='gld' else 'secondary',
                              model=model,horizon=h,n=len(frame),test_family=family,
                              family_size=2 if model=='gvz_only' else 4,
                              effect_cumulative_per_training_sd=beta,se=se)
                    rows.append(dict(**base,hac_lags=lag,p=float(fit['p'][1]),
                                     ci95_low=beta-norm.ppf(.975)*se,ci95_high=beta+norm.ppf(.975)*se))
                    if lag==12:
                        if model=='gvz_given_historical':
                            result=bootstrap_partial(x[:,0],x[:,1],y,index,beta,se)
                        else:result=boot_slopes(x[:,0],y,index,beta,se)
                        boot.append(dict(**base,**result))
            for phase in range(h):
                subset=np.arange(phase,len(frame),h)
                fit=ols(y[subset],z.iv_log.to_numpy()[subset],lags=3)
                phases.append(dict(asset=asset,horizon=h,phase=phase,n=len(subset),
                                   first_signal=str(frame.signal_date.iloc[subset[0]].date()),
                                   effect_cumulative_per_training_sd=float(fit['beta'][1]),
                                   se=float(fit['se'][1]),p=float(fit['p'][1])))
            print('GVZ tests completed',asset,h,'months',len(frame),'signals',flush=True)
    coefficients=pd.DataFrame(rows)
    for _,group in coefficients.groupby(['asset','hac_lags','test_family']):
        assert len(group)==group.family_size.iloc[0]
        coefficients.loc[group.index,'p_holm']=holm(group.p)
    bootstrap=pd.DataFrame(boot)
    for _,group in bootstrap.groupby(['asset','test_family']):bootstrap.loc[group.index,'p_boot_holm']=holm(group.p_boot)
    nonoverlap=pd.DataFrame(phases)
    for _,group in nonoverlap.groupby('asset'):nonoverlap.loc[group.index,'p_holm9']=holm(group.p)
    coefficients.to_csv(OUT/'implied_volatility_results.csv',index=False)
    bootstrap.to_csv(OUT/'implied_volatility_bootstrap.csv',index=False)
    nonoverlap.to_csv(OUT/'implied_volatility_nonoverlap.csv',index=False)
    record=dict(completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),classification=plan['classification'],
                samples=samples,coefficient_rows=len(coefficients),bootstrap_rows=len(bootstrap),phase_rows=len(nonoverlap),
                primary_family_size=2,secondary_comparison_family_size=4,
                original_protocol_unchanged=True,source_hashes_verified=True,
                gvz_strictly_predates_signal=True,prelaunch_values_excluded=True,
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                plan_sha256=hashlib.sha256((ROOT/'implied_volatility_addendum.json').read_bytes()).hexdigest())
    (OUT/'implied_volatility_receipt.json').write_text(json.dumps(record,indent=2))
    print(coefficients[coefficients.hac_lags==12][['asset','model','horizon','n','effect_cumulative_per_training_sd','p','p_holm']].to_string(index=False))
    print(bootstrap[['asset','model','horizon','p_boot','p_boot_holm']].to_string(index=False))
    print('IMPLIED_VOLATILITY_COMPLETE',flush=True)


if __name__=='__main__':main()
