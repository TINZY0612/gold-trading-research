"""Return tests using independently verified three and six month gold IV."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import numpy as np
import pandas as pd
from data_audit import legacy,licensed_series
from horizon_study import forward_targets,boot_slopes
from statistical_methods import ols,holm,norm,circular_indices

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'
HORIZONS=[3,6]
SPECS=['calendar_date','month_end','quote_anchored']
CUTOFF=pd.Timestamp('2025-10-31')


def daily_cash_index(price,rf):
    """Distribute each realised month RF geometrically across full price sessions."""
    periods=price.index.to_period('M')
    counts=pd.Series(periods).value_counts()
    rates=rf.reindex(periods).to_numpy()
    assert np.isfinite(rates).all() and (rates>-1).all()
    log_factors=np.log1p(rates)/counts.reindex(periods).to_numpy()
    return pd.Series(np.exp(np.cumsum(log_factors)),index=price.index)


def dated_target(price,cash,start,scheduled,cutoff=CUTOFF,max_days=5):
    if pd.isna(scheduled) or scheduled>cutoff:return None
    loc=price.index.get_indexer([scheduled],method='ffill')[0]
    if loc<0:return None
    end=price.index[loc]
    if (scheduled-end).days>max_days or end<=start:return None
    assert start in price.index and end in cash.index
    gold=float(price.loc[end]/price.loc[start]-1)
    bills=float(cash.loc[end]/cash.loc[start]-1)
    return dict(excess=gold-bills,gold_return=gold,cash_return=bills,end=end,scheduled=scheduled,
                endpoint_gap_days=(scheduled-end).days,holding_days=(end-start).days)


def prepare_frame(raw,price,tenors):
    raw=raw.loc[:CUTOFF].copy()
    price=price.loc[:CUTOFF].copy()
    raw['signal_date']=pd.to_datetime(raw.signal_date)
    rf=raw.rf.copy();rf.index=rf.index.to_period('M')
    cash=daily_cash_index(price,rf)
    quotes=tenors[['iv3','iv6']].dropna().reset_index(names='quote_date')
    left=pd.DataFrame({'signal_month':raw.index,'signal_date':raw.signal_date})
    prior=pd.merge_asof(left.sort_values('signal_date'),quotes.sort_values('quote_date'),
                        left_on='signal_date',right_on='quote_date',direction='backward',
                        allow_exact_matches=False,tolerance=pd.Timedelta(days=5)).set_index('signal_month')
    frame=raw.join(prior[['quote_date','iv3','iv6']]).dropna(subset=['quote_date','iv3','iv6'])
    monthly=forward_targets(raw,HORIZONS)
    for h in HORIZONS:
        for spec in SPECS:
            records=[]
            for signal,row in frame.iterrows():
                start=pd.Timestamp(row.signal_date)
                if spec=='month_end':scheduled=pd.to_datetime(monthly.loc[signal,f'end{h}'])
                else:
                    anchor=start if spec=='calendar_date' else pd.Timestamp(row.quote_date)
                    scheduled=anchor+pd.DateOffset(months=h)
                result=dated_target(price,cash,start,scheduled)
                records.append(result or {})
            targets=pd.DataFrame(records,index=frame.index).add_suffix(f'_{spec}_{h}')
            frame=frame.join(targets)
        frame[f'iv_log_{h}']=np.log(frame[f'iv{h}'])
    frame=frame.dropna(subset=[f'excess_{spec}_{h}' for spec in SPECS for h in HORIZONS])
    frame['quote_age_days']=(frame.signal_date-frame.quote_date).dt.days
    assert frame.quote_age_days.between(1,5).all()
    assert (np.diff(frame.index.to_period('M').asi8)==1).all()
    for h in HORIZONS:
        np.testing.assert_allclose(frame[f'excess_month_end_{h}'],monthly.loc[frame.index,f'y{h}'],atol=2e-12)
    return frame


def main():
    plan=json.loads((ROOT/'tenor_horizon_addendum.json').read_text())
    assert hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()==plan['original_protocol_sha256']
    for path,digest in plan['source_hashes'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
    tenors=pd.read_csv(ROOT/'raw/tenor_implied/tenor_normalized.csv',index_col=0,parse_dates=True)
    inputs,_=legacy.load_inputs()
    spot=licensed_series('gold_spot_daily','BID');spot=spot.loc[spot.index.weekday<5]
    rows=[];phases=[];samples=[]
    for asset,price in [('spot',spot),('gld',inputs['gld'])]:
        raw=pd.read_csv(ROOT/f'audit/features_{asset}.csv',index_col=0,parse_dates=True)
        frame=prepare_frame(raw,price,tenors)
        frame.to_csv(OUT/f'tenor_observations_{asset}.csv',index_label='signal_month')
        index=circular_indices(len(frame),reps=4999,block=24,seed=20261122)
        samples.append(dict(asset=asset,role='primary' if asset=='spot' else 'secondary',n=len(frame),
            first_signal=str(frame.signal_date.iloc[0].date()),last_signal=str(frame.signal_date.iloc[-1].date()),
            first_quote=str(frame.quote_date.iloc[0].date()),max_quote_age_days=int(frame.quote_age_days.max()),
            excluded_source_quotes_selected=int(frame.quote_date.isin(pd.to_datetime(plan['source_exclusions'])).sum()),
            tenor_log_correlation=float(frame.iv_log_3.corr(frame.iv_log_6))))
        for h in HORIZONS:
            x=((frame[f'iv_log_{h}']-frame[f'iv_log_{h}'].iloc[:120].mean())/frame[f'iv_log_{h}'].iloc[:120].std(ddof=1)).to_numpy()
            for spec in SPECS:
                y=frame[f'excess_{spec}_{h}'].to_numpy()
                for lag in [12,6,24]:
                    fit=ols(y,x,lags=lag)
                    beta,se=float(fit['beta'][1]),float(fit['se'][1])
                    row=dict(asset=asset,role='primary' if asset=='spot' and spec=='calendar_date' else 'secondary',
                             endpoint=spec,horizon=h,ric=plan['series'][str(h)],n=len(frame),hac_lags=lag,
                             effect=beta,se=se,p=float(fit['p'][1]),ci95_low=beta-norm.ppf(.975)*se,
                             ci95_high=beta+norm.ppf(.975)*se,predictor_training_sd=float(frame[f'iv_log_{h}'].iloc[:120].std(ddof=1)))
                    if lag==12:row.update(boot_slopes(x,y,index,beta,se))
                    rows.append(row)
                if spec=='calendar_date':
                    for phase in range(h):
                        ix=np.arange(phase,len(frame),h)
                        starts=frame.signal_date.iloc[ix].to_numpy();ends=frame[f'end_calendar_date_{h}'].iloc[ix].to_numpy()
                        assert (starts[1:]>=ends[:-1]).all()
                        fit=ols(y[ix],x[ix],lags=3)
                        phases.append(dict(asset=asset,horizon=h,phase=phase,n=len(ix),p=float(fit['p'][1]),
                                           effect=float(fit['beta'][1]),se=float(fit['se'][1]),outcome_intervals_disjoint=True))
                print('Tenor test completed',asset,h,spec,len(frame),'signals',flush=True)
    result=pd.DataFrame(rows)
    for _,group in result.groupby(['asset','endpoint','hac_lags']):
        assert len(group)==2
        result.loc[group.index,'p_holm2']=holm(group.p)
    for _,group in result[result.hac_lags==12].groupby(['asset','endpoint']):
        result.loc[group.index,'p_boot_holm2']=holm(group.p_boot)
    phase_frame=pd.DataFrame(phases)
    for _,group in phase_frame.groupby('asset'):
        assert len(group)==9
        phase_frame.loc[group.index,'p_holm9']=holm(group.p)
    result.to_csv(OUT/'tenor_horizon_tests.csv',index=False)
    phase_frame.to_csv(OUT/'tenor_horizon_nonoverlap.csv',index=False)
    receipt=dict(completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),classification=plan['classification'],
        samples=samples,coefficient_rows=len(result),phase_rows=len(phase_frame),
        monthly_targets_reconciled_to_original=True,all_endpoint_specs_share_signal_dates=True,
        source_anomalies_excluded_without_rescaling=True,original_protocol_unchanged=True,
        source_hashes_verified=True,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        plan_sha256=hashlib.sha256((ROOT/'tenor_horizon_addendum.json').read_bytes()).hexdigest())
    (OUT/'tenor_horizon_receipt.json').write_text(json.dumps(receipt,indent=2))
    print(result[(result.asset=='spot')&(result.hac_lags==12)][['endpoint','horizon','n','effect','p','p_holm2','p_boot','p_boot_holm2']].to_string(index=False))


if __name__=='__main__':main()
