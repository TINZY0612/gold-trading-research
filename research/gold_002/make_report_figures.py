"""Readable net wealth panels for every presented strategy and sample."""
from pathlib import Path
import json
import os
import sys
import textwrap
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'gold_001/.deps'))
os.environ['MPLCONFIGDIR']=str(ROOT/'mpl_config')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from strategy_comparison import FACTORS,LABELS,RULES,ORDER

OUT=ROOT/'figures/report'
OUT.mkdir(exist_ok=True)
GROUPS={
 'factors':['individual_'+f for f in FACTORS]+['historical_mean'],
 'rules':['momentum_only','vol_only','policy_only','momentum_policy','momentum_vol','policy_vol'],
 'combinations':['video_rule','equal_combination','joint_ols','ridge','training_selected','buy_hold']}
TITLES={'spot_release_verified':'Spot gold March 2004 to October 2025','gld':'GLD January 2015 to October 2025',
        'spot_long':'Spot gold January 1987 to October 2025'}


def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,
                         'xtick.labelsize':11,'ytick.labelsize':11,'axes.titlesize':12,
                         'legend.fontsize':11,'path.simplify':True})
    ledger=pd.read_csv(ROOT/'analysis/strategy_ledgers.csv.gz',parse_dates=['date'])
    manifest=[]
    def save(fig,name,description,coverage):
        for ext in ['png','svg']:fig.savefig(OUT/(name+'.'+ext),dpi=230,bbox_inches='tight')
        plt.close(fig)
        manifest.append(dict(name='report/'+name,description=description,portfolio_coverage=coverage))
    def dates(ax):
        locator=mdates.AutoDateLocator(minticks=3,maxticks=4)
        ax.xaxis.set_major_locator(locator);ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    for sample in TITLES:
        wealth=ledger[ledger['sample']==sample].pivot(index='date',columns='strategy',values='nav')
        lower=float(wealth.min().min())*.95;upper=float(wealth.max().max())*1.05
        for group,names in GROUPS.items():
            fig,axes=plt.subplots(3,2,figsize=(9,8.3),layout='constrained')
            for ax,name in zip(axes.flat,names):
                ax.plot(wealth.index,wealth.buy_hold,color='#8c8c8c',lw=1.1,ls='--',label='Gold buy and hold')
                ax.plot(wealth.index,wealth.bills,color='#a47b1b',lw=1.1,ls=':',label='Treasury bills')
                ax.plot(wealth.index,wealth[name],color='#245c9a',lw=1.4,label='Strategy')
                ax.set_yscale('log');ax.set_ylim(lower,upper);dates(ax)
                ax.set_title(textwrap.fill(LABELS[name],31));ax.set_ylabel('Net wealth')
            handles,labels=axes.flat[0].get_legend_handles_labels()
            fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False)
            save(fig,sample+'_'+group,TITLES[sample]+' '+group+' net wealth paths',
                 [dict(sample=sample,strategy=n) for n in names+['bills']])
    fig,axes=plt.subplots(2,2,figsize=(9,6.2),layout='constrained')
    for col,sample in enumerate(['spot_release_verified','gld']):
        w=ledger[ledger['sample']==sample].pivot(index='date',columns='strategy',values='nav')
        for name,color in [('buy_hold','#8c8c8c'),('video_rule','#245c9a'),('policy_only','#a64e78')]:
            axes[0,col].plot(w.index,w[name],label=LABELS[name],color=color,lw=1.3)
            axes[1,col].plot(w.index,(w[name]/w[name].cummax()-1)*100,color=color,lw=1.1)
        axes[0,col].set_title('Primary spot' if col==0 else 'GLD')
        axes[0,col].set_yscale('log');axes[0,col].set_ylabel('Net wealth')
        axes[1,col].set_ylabel('Drawdown percent')
        for ax in axes[:,col]:dates(ax)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=1,frameon=False)
    save(fig,'strategy_choice','Candidate comparison and daily drawdown',[])
    periods=pd.read_csv(ROOT/'analysis/strategy_subperiods.csv')
    fig,axes=plt.subplots(1,3,figsize=(10,8.5),sharey=True,layout='constrained',gridspec_kw={'width_ratios':[4,2,5]})
    short=['Momentum forecast','Volatility forecast','Policy forecast','Reserves forecast','Inflation forecast',
           'Momentum rule','Volatility sizing','Policy rule','Momentum policy','Momentum volatility','Policy volatility',
           'All three rules','Historical mean','Equal forecasts','Joint OLS','Ridge','Training selected','Buy and hold','Treasury bills']
    for ax,sample in zip(axes,['spot_release_verified','gld','spot_long']):
        f=periods[periods['sample']==sample].copy();f['period']=f.first_target+' to '+f.last_target
        columns=f.period.drop_duplicates().tolist()
        matrix=f.pivot(index='strategy',columns='period',values='sharpe').reindex(index=ORDER,columns=columns)
        cmap=plt.get_cmap('RdBu').copy();cmap.set_bad('#dddddd')
        im=ax.imshow(matrix.to_numpy(),aspect='auto',cmap=cmap,vmin=-.8,vmax=1.4)
        ax.set_yticks(range(len(ORDER)),short);ax.set_xticks(range(len(columns)),[p[:4]+'\nto '+p[-7:-3] for p in columns])
        ax.set_title({'spot_release_verified':'Primary spot','gld':'GLD','spot_long':'Long spot'}[sample])
        for i in range(len(ORDER)):
            for j in range(len(columns)):
                value=matrix.iloc[i,j]
                ax.text(j,i,'NA' if pd.isna(value) else f'{value:.2f}',ha='center',va='center',fontsize=11,
                        color='white' if pd.notna(value) and (value>1.05 or value<-.5) else 'black')
        ax.grid(False)
    fig.colorbar(im,ax=axes,orientation='horizontal',fraction=.035,pad=.03,label='Historical excess return Sharpe')
    save(fig,'subperiod_sharpe','All strategies across descriptive historical partitions',[])
    implied=pd.read_csv(ROOT/'analysis/implied_sizing_ledgers.csv.gz',parse_dates=['date'])
    fig,axes=plt.subplots(3,2,figsize=(9,8.2),layout='constrained')
    colours={'historical_ewma':'#245c9a','gvz':'#a64e78','iv3':'#00877c','iv6':'#c96b32'}
    risk_labels={'historical_ewma':'Historical EWMA','gvz':'GVZ','iv3':'Three month IV','iv6':'Six month IV'}
    coverage=[]
    for col,asset in enumerate(['spot','gld']):
        w=implied[implied.asset==asset].pivot(index='date',columns='strategy',values='nav')
        for row,(group,title) in enumerate([('always_gold','Volatility sizing'),('momentum','Momentum and volatility'),('momentum_policy','Momentum policy and volatility')]):
            ax=axes[row,col]
            for risk in colours:
                name=group+'_'+risk
                ax.plot(w.index,w[name],label=risk_labels[risk],color=colours[risk],lw=1.25)
                coverage.append(dict(asset=asset,strategy=name))
            ax.plot(w.index,w.buy_hold,label='Gold buy and hold',color='#888888',ls='--',lw=1.)
            ax.plot(w.index,w.bills,label='Treasury bills',color='#a47b1b',ls=':',lw=1.)
            ax.set_title(('Spot ' if col==0 else 'GLD ')+title);ax.set_yscale('log');ax.set_ylabel('Net wealth');dates(ax)
        coverage.extend([dict(asset=asset,strategy='buy_hold'),dict(asset=asset,strategy='bills')])
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False)
    save(fig,'implied_sizing','Matched historical and implied volatility allocation wealth paths',coverage)
    # Recover all five existing short extensions from their frozen forecasts.
    # No return model is reestimated and no new short rule is selected.
    from data_audit import licensed_series,legacy
    from trading_study import simulate_short,CostScenario,extra_metrics
    import hashlib
    inputs,_=legacy.load_inputs()
    price=licensed_series('gold_spot_daily','BID')
    price=price.loc[price.index.weekday<5]
    fc=pd.read_csv(ROOT/'analysis/forecasts_spot_release_verified.csv',index_col=0,parse_dates=True)
    start=pd.Period(fc.target_month.iloc[0],freq='M').to_timestamp()
    end=pd.Period(fc.target_month.iloc[-1],freq='M').to_timestamp('M')
    summary=pd.read_csv(ROOT/'analysis/short_summary.csv')
    base=ledger[ledger['sample']=='spot_release_verified'].pivot(index='date',columns='strategy',values='nav')
    fig,axes=plt.subplots(3,2,figsize=(9,8.3),layout='constrained')
    short_coverage=[]
    for ax,name in zip(axes.flat,['historical_mean','equal_combination','joint_ols','ridge','training_selected']):
        long=(.16/fc.vol).clip(upper=1)
        short=(.16/fc.vol).clip(upper=.5)
        target=long.where(fc[name]>0,-short.where(fc[name]<0,0))
        run=simulate_short(price,inputs['rf'],target,pd.to_datetime(fc.signal_date),start,end,scenario=CostScenario())
        actual=extra_metrics(run,inputs['rf'],price.resample('ME').last().pct_change())
        expected=summary[(summary['sample']=='spot_release_verified')&(summary.strategy==name)].iloc[0]
        for metric in ['cagr','sharpe','max_drawdown','final_wealth']:
            assert np.isclose(actual[metric],expected[metric],rtol=1e-10,atol=1e-12),(name,metric)
        ax.plot(base.index,base.buy_hold,color='#888888',ls='--',lw=1.,label='Gold buy and hold')
        ax.plot(base.index,base[name],color='#00877c',lw=1.2,label='Long only')
        ax.plot(run.daily.index,run.daily.nav,color='#245c9a',lw=1.3,label='Long and short')
        ax.set_title(textwrap.fill(LABELS[name],31));ax.set_yscale('log');ax.set_ylabel('Net wealth');dates(ax)
        short_coverage.append(dict(short_sample='spot_release_verified',strategy=name))
    ax=axes.flat[-1]
    ax.plot(base.index,base.buy_hold,color='#888888',ls='--',lw=1.3)
    ax.plot(base.index,base.bills,color='#a47b1b',ls=':',lw=1.3)
    ax.set_title('Gold and Treasury bills');ax.set_yscale('log');ax.set_ylabel('Net wealth');dates(ax)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False)
    save(fig,'short_extensions','All five reported primary short extensions and long only comparators',short_coverage)
    (ROOT/'analysis/short_plot_verification.json').write_text(json.dumps(dict(all_checks_passed=True,
        portfolios_reconciled=5,metrics=['cagr','sharpe','max_drawdown','final_wealth'],
        forecast_sha256=hashlib.sha256((ROOT/'analysis/forecasts_spot_release_verified.csv').read_bytes()).hexdigest(),
        summary_sha256=hashlib.sha256((ROOT/'analysis/short_summary.csv').read_bytes()).hexdigest()),indent=2))
    (ROOT/'figures/report_figure_manifest.json').write_text(json.dumps(manifest,indent=2))
    covered={(p['sample'],p['strategy']) for r in manifest for p in r['portfolio_coverage'] if 'sample' in p}
    assert covered=={(sample,name) for sample in TITLES for name in ORDER}
    assert len(coverage)==28
    print('Report figures complete:',len(manifest),'figures; all85 portfolios covered')


if __name__=='__main__':main()
