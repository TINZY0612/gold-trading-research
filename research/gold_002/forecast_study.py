"""Phase3 expanding historical forecasts. No full-sample model selection."""
from pathlib import Path
import datetime as dt
import json
import hashlib
import numpy as np
import pandas as pd
from statistical_methods import ols,holm,paired_mean_test,norm
from individual_study import sample_frames,protocol_check,FAMILIES

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'
COMBINED=['equal_combination','joint_ols','ridge','training_selected']
GRID=[.01,.1,1,10,100]

def predict_ols(x,y,new):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float);new=np.asarray(new,dtype=float)
    mean=x.mean(axis=0);scale=x.std(axis=0,ddof=1)
    scale=np.where(scale>1e-12,scale,1)
    design=np.column_stack([np.ones(len(y)),(x-mean)/scale])
    beta=np.linalg.lstsq(design,y,rcond=None)[0]
    return float(np.r_[1,(new-mean)/scale]@beta)

def predict_ridge(x,y,new,penalty):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float);new=np.asarray(new,dtype=float)
    mean=x.mean(axis=0);scale=x.std(axis=0,ddof=1)
    scale=np.where(scale>1e-12,scale,1)
    z=(x-mean)/scale
    coef=np.linalg.solve(z.T@z+penalty*np.eye(x.shape[1]),z.T@(y-y.mean()))
    return float(y.mean()+((new-mean)/scale)@coef)

def tune_ridge(x,y):
    folds=[]
    for end in range(60,len(y)-11,12):folds.append((end,min(end+12,len(y))))
    assert folds,'Insufficient chronological ridge folds'
    scores={}
    for penalty in GRID:
        errors=[]
        for end,stop in folds:
            for j in range(end,stop):
                # A twelve-month block is predicted using the preceding frozen
                # fold training window, not any validation outcomes.
                forecast=predict_ridge(x[:end],y[:end],x[j],penalty)
                errors.append((y[j]-forecast)**2)
        scores[penalty]=float(np.mean(errors))
    best=min(GRID,key=lambda penalty:(scores[penalty],-penalty))
    return best,scores,folds

def expanding_forecasts(f,families=FAMILIES):
    rows=[];cv=[]
    current_year=None;penalty=None
    for i in range(120,len(f)):
        row=f.iloc[i]
        train=f.iloc[:i]
        train=train.loc[train.target_observed<=row.signal_date]
        assert len(train)>=120
        assert train.target_observed.max()<=row.signal_date
        x=train[families].to_numpy(dtype=float);y=train.target.to_numpy(dtype=float)
        new=row[families].to_numpy(dtype=float)
        uni={};pvalues=[]
        for k,family in enumerate(families):
            uni[family]=predict_ols(x[:,[k]],y,new[[k]])
            sd=x[:,k].std(ddof=1)
            fit=ols(y,(x[:,k]-x[:,k].mean())/(sd if sd>1e-12 else 1))
            pvalues.append(fit['p'][1])
        selected=[family for family,p in zip(families,holm(pvalues)) if p<.05]
        year=row.target_month[:4]
        if year!=current_year:
            penalty,scores,folds=tune_ridge(x,y)
            cv.append(dict(signal_month=str(f.index[i].date()),target_year=year,training_n=len(y),
              last_training_outcome=str(train.target_observed.max().date()),penalty=penalty,
              mse_by_lambda=scores,folds=[dict(train_n=end,validation_n=stop-end) for end,stop in folds]))
            current_year=year
        forecasts=dict(historical_mean=float(y.mean()),equal_combination=float(np.mean(list(uni.values()))),
          joint_ols=predict_ols(x,y,new),ridge=predict_ridge(x,y,new,penalty),
          training_selected=float(np.mean([uni[n] for n in selected])) if selected else float(y.mean()))
        forecasts.update({'individual_'+k:v for k,v in uni.items()})
        for k,family in enumerate(families):
            keep=[j for j in range(len(families)) if j!=k]
            forecasts['omit_'+family]=predict_ols(x[:,keep],y,new[keep])
        rows.append(dict(signal_month=f.index[i],signal_date=row.signal_date,target_month=row.target_month,
          target_observed=row.target_observed,target=float(row.target),training_n=len(train),
          last_training_outcome=train.target_observed.max(),selected_families=','.join(selected),
          ridge_lambda=penalty,vol=float(row.vol),constant_variance=float(train.future_variance_proxy.mean()),
          variance_proxy=float(row.future_variance_proxy),**forecasts))
    return pd.DataFrame(rows).set_index('signal_month'),cv

def evaluate(sample,f):
    base=(f.target-f.historical_mean).to_numpy()**2
    loss=[]
    for name in COMBINED+['individual_'+k for k in FAMILIES if 'individual_'+k in f]+[k for k in f if k.startswith('omit_')]:
        e=(f.target-f[name]).to_numpy()
        difference=base-e*e
        bootstrap=paired_mean_test(difference)
        row=dict(sample=sample,model=name,n=len(f),oos_r2=float(1-np.mean(e*e)/np.mean(base)),
                 mspe=float(np.mean(e*e)),**{k:v for k,v in bootstrap.items() if k!='n'})
        if name=='joint_ols':
            adjusted=difference+(f.historical_mean-f[name]).to_numpy()**2
            fit=ols(adjusted,np.empty((len(f),0)))
            row['clark_west_z']=float(fit['beta'][0]/fit['se'][0])
            row['clark_west_p']=float(norm.sf(row['clark_west_z']))
            row['comparison_p']=row['clark_west_p']
        else:row['comparison_p']=row['p_one_sided']
        loss.append(row)
    chosen=[r for r in loss if r['model'] in COMBINED]
    for row,p in zip(chosen,holm([r['comparison_p'] for r in chosen])):row['comparison_p_holm']=float(p)
    cumulative=pd.DataFrame({name:np.cumsum(base-(f.target-f[name]).to_numpy()**2) for name in COMBINED},index=f.index)
    cumulative.to_csv(OUT/f'cumulative_loss_improvement_{sample}.csv',index_label='signal_month')
    variance=[]
    actual=f.variance_proxy.to_numpy();constant=f.constant_variance.to_numpy();ewma=f.vol.to_numpy()**2
    assert (actual>0).all() and (constant>0).all() and (ewma>0).all()
    for name,a,b in [('MSE_variance',(actual-constant)**2,(actual-ewma)**2),
                     ('QLIKE',np.log(constant)+actual/constant,np.log(ewma)+actual/ewma)]:
        variance.append(dict(sample=sample,loss=name,constant_loss=float(a.mean()),ewma_loss=float(b.mean()),**paired_mean_test(a-b)))
    for r,p in zip(variance,holm([r['p_one_sided'] for r in variance])):r['p_holm']=float(p)
    return loss,variance

def main():
    protocol_check()
    frames=sample_frames()
    losses=[];variance=[]
    for sample,f in frames.items():
        if sample=='spot_public':continue
        forecast,cv=expanding_forecasts(f)
        forecast.to_csv(OUT/f'forecasts_{sample}.csv',index_label='signal_month')
        (OUT/f'ridge_cv_{sample}.json').write_text(json.dumps(cv,indent=2))
        a,b=evaluate(sample,forecast);losses.extend(a);variance.extend(b)
        print('Completed forecasts',sample,len(forecast),flush=True)
    # Fixed secondary extension without reserves. Same historical start and
    # initial training length. Do not mix this with five-family comparisons.
    recent=pd.read_csv(ROOT/'audit/features_spot.csv',index_col=0,parse_dates=True)
    recent['signal_date']=pd.to_datetime(recent.signal_date)
    recent['target_observed']=pd.to_datetime(recent.target_observed)
    four=[k for k in FAMILIES if k!='reserves']
    recent=recent.loc['1994-02-28':].dropna(subset=four+['target'])
    forecast,cv=expanding_forecasts(recent,four)
    forecast.to_csv(OUT/'forecasts_recent_four_family.csv',index_label='signal_month')
    (OUT/'ridge_cv_recent_four_family.json').write_text(json.dumps(cv,indent=2))
    a,b=evaluate('recent_four_family',forecast);losses.extend(a);variance.extend(b)
    pd.DataFrame(losses).to_csv(OUT/'forecast_comparisons.csv',index=False)
    pd.DataFrame(variance).to_csv(OUT/'variance_comparisons.csv',index=False)
    (OUT/'phase3_receipt.json').write_text(json.dumps(dict(phase='EXPANDING FORECASTS',completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
       code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()),indent=2))
    print('PHASE3_COMPLETE',flush=True)

if __name__=='__main__':main()
