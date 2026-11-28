"""Phase4 delayed execution, net economic outcomes and paired uncertainty."""
from pathlib import Path
import datetime as dt
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from statistical_methods import ols,circular_indices,norm
from individual_study import sample_frames,protocol_check
from data_audit import licensed_series,legacy
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'gold_001'))
from short_backtest import simulate_short,CostScenario

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis'
MODELS=['historical_mean','equal_combination','joint_ols','ridge','training_selected']
BENCHMARKS=['bills','buy_hold','vol_only','fixed_initial_risk','momentum_vol','video_rule']

def extra_metrics(run,rf,gold_returns):
    returns=run.monthly.to_numpy()
    cash=rf.reindex(run.monthly.index.to_period('M')).to_numpy()
    excess=returns-cash
    scale=excess.std(ddof=1)
    downside=np.sqrt(np.mean(np.minimum(excess,0)**2))
    count=max(1,int(np.ceil(.05*len(returns))))
    alpha=ols(excess,gold_returns.reindex(run.monthly.index).to_numpy()-cash)
    metrics=dict(run.metrics)
    metrics.update(sharpe=float(np.sqrt(12)*excess.mean()/scale) if scale>1e-12 else np.nan,
      sortino=float(np.sqrt(12)*excess.mean()/downside) if downside>1e-12 else np.nan,
      monthly_es5_return=float(np.sort(returns)[:count].mean()),es5_tail_months=count,
      alpha_annual_arithmetic=float(12*alpha['beta'][0]),alpha_se_annual=float(12*alpha['se'][0]),
      alpha_p=float(alpha['p'][0]),gold_beta=float(alpha['beta'][1]),
      alpha_ci95_low=float(12*(alpha['beta'][0]-norm.ppf(.975)*alpha['se'][0])),
      alpha_ci95_high=float(12*(alpha['beta'][0]+norm.ppf(.975)*alpha['se'][0])))
    if scale<=1e-12:
        # An all-cash excess return is numerically zero. Floating point
        # compounding residuals do not support a t statistic or an alpha test.
        metrics.update(alpha_annual_arithmetic=0.,alpha_se_annual=0.,alpha_p=np.nan,
                       gold_beta=0.,alpha_ci95_low=0.,alpha_ci95_high=0.)
    for gamma in (1,3,5):metrics[f'ce_excess_gamma{gamma}']=float(12*(excess.mean()-gamma/2*excess.var(ddof=1)))
    return metrics

def performance_intervals(a,b,rf):
    assert a.index.equals(b.index)
    cash=rf.reindex(a.index.to_period('M')).to_numpy()
    aa=a.to_numpy();bb=b.to_numpy()
    ix=circular_indices(len(a))
    ax=aa[ix]-cash[ix];bx=bb[ix]-cash[ix]
    sharp=lambda x:np.sqrt(12)*x.mean(axis=1)/x.std(axis=1,ddof=1)
    sr=sharp(ax)-sharp(bx)
    ce=lambda x:12*(x.mean(axis=1)-1.5*x.var(axis=1,ddof=1))
    cd=ce(ax)-ce(bx)
    ca=np.exp(np.log1p(aa[ix]).mean(axis=1)*12)-1
    cb=np.exp(np.log1p(bb[ix]).mean(axis=1)*12)-1
    result=dict(months=len(a),bootstrap_draws=2000,block_months=12,
      observed_delta_sharpe=float(sharp((aa-cash)[None,:])[0]-sharp((bb-cash)[None,:])[0]),
      observed_delta_ce_gamma3=float(ce((aa-cash)[None,:])[0]-ce((bb-cash)[None,:])[0]))
    for name,array in [('delta_sharpe',sr),('delta_ce_gamma3',cd),('delta_cagr',ca-cb)]:
        result[name+'_ci95_low']=float(np.quantile(array,.025));result[name+'_ci95_high']=float(np.quantile(array,.975))
    return result

def main():
    protocol=protocol_check()
    inputs,_=legacy.load_inputs()
    spot=licensed_series('gold_spot_daily','BID')
    spot=spot.loc[spot.index.weekday<5]
    source_frames=sample_frames()
    full_spot=pd.read_csv(ROOT/'audit/features_spot.csv',index_col=0,parse_dates=True)
    only=sys.argv[1] if len(sys.argv)>1 else None
    summary=[];short_summary=[];intervals=[]
    if only:
        for filename,target in [('trading_summary.csv',summary),('short_summary.csv',short_summary),('performance_intervals.csv',intervals)]:
            old=pd.read_csv(OUT/filename)
            target.extend(old.loc[old['sample']!=only].to_dict('records'))
    samples=[only] if only else ['spot_long','spot_release_verified','gld','recent_four_family']
    for sample in samples:
        fc=pd.read_csv(OUT/f'forecasts_{sample}.csv',index_col=0,parse_dates=True)
        features=source_frames.get(sample,full_spot.loc['1994-02-28':].dropna(subset=['momentum','volatility','policy','inflation','target']))
        price=inputs['gld'] if sample=='gld' else spot
        signal_dates=pd.to_datetime(fc.signal_date)
        start=pd.Period(fc.target_month.iloc[0],freq='M').to_timestamp()
        end=pd.Period(fc.target_month.iloc[-1],freq='M').to_timestamp('M')
        gold_returns=price.resample('ME').last().pct_change()
        original=features.loc[features.index<fc.index[0]].dropna(subset=['target'])
        initial=original.iloc[:120]
        fixed=min(1,.16/(initial.gold_return.std(ddof=1)*np.sqrt(12)))
        assert len(initial)==120
        baseline={}
        for budget in (.10,.15,.16,.20):
            size=(budget/fc.vol).clip(upper=1)
            targets={name:size.where(fc[name]>0,0) for name in MODELS}
            targets.update(bills=pd.Series(0.,index=fc.index),buy_hold=pd.Series(1.,index=fc.index),
              vol_only=size,fixed_initial_risk=pd.Series(fixed,index=fc.index),
              momentum_vol=(features.M.reindex(fc.index)*budget/fc.vol).clip(0,1),
              video_rule=((features.M.reindex(fc.index)+features.F.reindex(fc.index))/2*budget/fc.vol).clip(0,1))
            for cost in (0,5,20):
                for name,target in targets.items():
                    run=legacy.simulate(price,inputs['rf'],target,signal_dates,start,end,cost_bps=cost,buy_hold=name=='buy_hold')
                    row=dict(sample=sample,strategy=name,risk_budget=budget,cost_bps=cost,**extra_metrics(run,inputs['rf'],gold_returns))
                    summary.append(row)
                    if budget==.16 and cost==5:
                        baseline[name]=run
                        run.daily.to_csv(OUT/f'ledger_{sample}_{name}.csv',index_label='date')
                        run.trades.to_csv(OUT/f'trades_{sample}_{name}.csv',index=False)
            print('Trading sensitivity',sample,budget,flush=True)
        returns=pd.DataFrame({k:v.monthly for k,v in baseline.items()})
        returns.to_csv(OUT/f'trading_returns_{sample}.csv',index_label='month_end')
        pd.DataFrame({k:v.daily.nav for k,v in baseline.items()}).to_csv(OUT/f'wealth_{sample}.csv',index_label='date')
        for name in MODELS+['momentum_vol','video_rule']:
            for benchmark in ('buy_hold','vol_only'):
                intervals.append(dict(sample=sample,strategy=name,benchmark=benchmark,**performance_intervals(baseline[name].monthly,baseline[benchmark].monthly,inputs['rf'])))
        for name in MODELS:
            long=(.16/fc.vol).clip(upper=1)
            short=(.16/fc.vol).clip(upper=.5)
            target=long.where(fc[name]>0,-short.where(fc[name]<0,0))
            run=simulate_short(price,inputs['rf'],target,signal_dates,start,end,scenario=CostScenario())
            short_summary.append(dict(sample=sample,strategy=name,**extra_metrics(run,inputs['rf'],gold_returns)))
            if name in ('joint_ols','ridge'):
                run.daily.to_csv(OUT/f'short_ledger_{sample}_{name}.csv',index_label='date')
                run.trades.to_csv(OUT/f'short_trades_{sample}_{name}.csv',index=False)
            intervals.append(dict(sample=sample,strategy=name+'_long_short',benchmark=name+'_long_only',**performance_intervals(run.monthly,baseline[name].monthly,inputs['rf'])))
        print('Economic evaluation complete',sample,flush=True)
    pd.DataFrame(summary).to_csv(OUT/'trading_summary.csv',index=False)
    pd.DataFrame(short_summary).to_csv(OUT/'short_summary.csv',index=False)
    pd.DataFrame(intervals).to_csv(OUT/'performance_intervals.csv',index=False)
    (OUT/'phase4_receipt.json').write_text(json.dumps(dict(phase='NET ECONOMIC EVALUATION',completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
      code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()),indent=2))
    print('PHASE4_COMPLETE',flush=True)

if __name__=='__main__':main()
