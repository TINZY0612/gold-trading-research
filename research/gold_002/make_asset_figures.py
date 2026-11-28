"""Separate asset panels using existing numerical exports for report version 3.1."""
from pathlib import Path
import json
import os
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'gold_001/.deps'))
os.environ['MPLCONFIGDIR']=str(ROOT/'mpl_config')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

OUT=ROOT/'figures/report'
DATA=ROOT/'analysis'
CATALOGUE=json.loads((DATA/'strategy_catalogue.json').read_text())
ORDER=[r['id'] for r in CATALOGUE]
LABELS={r['id']:r['label'] for r in CATALOGUE}


def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':12,
        'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.17})
    manifest=[]
    def save(figure,name,sources):
        for ext in ['png','svg']:figure.savefig(OUT/(name+'.'+ext),dpi=230,bbox_inches='tight')
        plt.close(figure);manifest.append(dict(name='report/'+name,sources=sources))
    def dates(ax):
        locator=mdates.AutoDateLocator(minticks=3,maxticks=5)
        ax.xaxis.set_major_locator(locator);ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ledger=pd.read_csv(DATA/'strategy_ledgers.csv.gz',parse_dates=['date'])
    implied=pd.read_csv(DATA/'implied_sizing_ledgers.csv.gz',parse_dates=['date'])
    periods=pd.read_csv(DATA/'strategy_subperiods.csv')
    monitor=pd.read_csv(DATA/'monitoring_summary.csv')
    summary=pd.read_csv(DATA/'trading_summary.csv')
    colours={'buy_hold':'#9d7720','vol_only':'#607d8b','momentum_vol':'#12817b','video_rule':'#8b496e','joint_ols':'#bd5e38','ridge':'#245c9a','historical_mean':'#555555','equal_combination':'#54a1b5','training_selected':'#6765a7'}
    for asset,sample in [('spot','spot_release_verified'),('gld','gld')]:
        w=ledger[ledger['sample']==sample].pivot(index='date',columns='strategy',values='nav')
        title='Refinitiv spot' if asset=='spot' else 'GLD'
        f,axes=plt.subplots(2,1,figsize=(9,5.4),layout='constrained')
        for name,color in [('buy_hold','#888888'),('video_rule','#245c9a'),('policy_only','#a64e78')]:
            axes[0].plot(w.index,w[name],label=LABELS[name],color=color,lw=1.4)
            axes[1].plot(w.index,(w[name]/w[name].cummax()-1)*100,color=color,lw=1.2)
        axes[0].set_yscale('log');axes[0].set_title(title);axes[0].set_ylabel('Net wealth')
        axes[1].set_ylabel('Drawdown percent')
        for ax in axes:dates(ax)
        f.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=1,frameon=False)
        save(f,asset+'_strategy_choice',['analysis/strategy_ledgers.csv.gz'])

        w=implied[implied.asset==asset].pivot(index='date',columns='strategy',values='nav')
        f,axes=plt.subplots(3,1,figsize=(9,8),layout='constrained')
        for ax,(group,label) in zip(axes,[('always_gold','Volatility sizing'),('momentum','Momentum and volatility'),('momentum_policy','Momentum policy and volatility')]):
            for risk,rlabel,color in [('historical_ewma','Historical EWMA','#245c9a'),('gvz','GVZ','#a64e78'),('iv3','Three month IV','#00877c'),('iv6','Six month IV','#c96b32')]:
                ax.plot(w.index,w[group+'_'+risk],label=rlabel,color=color,lw=1.25)
            ax.plot(w.index,w.buy_hold,label='Gold buy and hold',color='#888888',ls='--',lw=1)
            ax.plot(w.index,w.bills,label='Treasury bills',color='#a47b1b',ls=':',lw=1)
            ax.set_title(title+' '+label);ax.set_ylabel('Net wealth');ax.set_yscale('log');dates(ax)
        f.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
        save(f,asset+'_implied_sizing',['analysis/implied_sizing_ledgers.csv.gz'])

        samples=['spot_release_verified','spot_long'] if asset=='spot' else ['gld']
        f,axes=plt.subplots(1,len(samples),figsize=(9,8.2),sharey=True,squeeze=False,layout='constrained')
        short=['Momentum forecast','Volatility forecast','Policy forecast','Reserves forecast','Inflation forecast','Momentum rule','Volatility sizing','Policy rule','Momentum policy','Momentum volatility','Policy volatility','All three rules','Historical mean','Equal forecasts','Joint OLS','Ridge','Training selected','Buy and hold','Treasury bills']
        for ax,s in zip(axes.flat,samples):
            z=periods[periods['sample']==s].copy();z['period']=z.first_target+' to '+z.last_target
            columns=z.period.drop_duplicates().tolist()
            matrix=z.pivot(index='strategy',columns='period',values='sharpe').reindex(index=ORDER,columns=columns)
            cmap=plt.get_cmap('RdBu').copy();cmap.set_bad('#dddddd')
            im=ax.imshow(matrix.to_numpy(),aspect='auto',cmap=cmap,vmin=-.8,vmax=1.4)
            ax.set_yticks(range(len(ORDER)),short);ax.set_xticks(range(len(columns)),[p[:4]+'\nto '+p[-7:-3] for p in columns])
            ax.set_title({'spot_release_verified':'Primary spot','spot_long':'Long spot','gld':'GLD'}[s]);ax.grid(False)
            for i in range(len(ORDER)):
                for j in range(len(columns)):
                    value=matrix.iloc[i,j]
                    ax.text(j,i,'NA' if pd.isna(value) else f'{value:.2f}',ha='center',va='center',fontsize=11,color='white' if pd.notna(value) and (value>1.05 or value<-.5) else 'black')
        f.colorbar(im,ax=axes,orientation='horizontal',fraction=.035,pad=.03,label='Historical excess return Sharpe')
        save(f,asset+'_subperiod_sharpe',['analysis/strategy_subperiods.csv'])

        f,ax=plt.subplots(figsize=(9,4.1),layout='constrained')
        frequencies=['daily','monthly','quarterly','semiannual']
        for style,label,color in [('scheduled','Scheduled','#245c9a'),('state_change','State change','#8b496e')]:
            z=monitor[(monitor['sample']==sample)&(monitor.strategy=='video_rule')&(monitor.cost_bps==5)&(monitor['mode']==style)].set_index('frequency').reindex(frequencies)
            assert len(z)==4 and z.sharpe.notna().all(),(sample,style,monitor.columns.tolist())
            ax.plot(range(4),z.sharpe,'o-',label=label,color=color)
        bh=monitor[(monitor['sample']==sample)&(monitor.strategy=='buy_hold')&(monitor.cost_bps==5)].iloc[0].sharpe
        ax.axhline(bh,color='#9d7720',ls='--',label='Buy and hold')
        ax.set_xticks(range(4),['Daily','Monthly','Quarterly','Six monthly']);ax.set_ylabel('Calendar month excess Sharpe');ax.set_title(title);ax.legend()
        save(f,asset+'_monitoring',['analysis/monitoring_summary.csv'])

        f,ax=plt.subplots(figsize=(9,4.1),layout='constrained')
        for name in ['buy_hold','vol_only','momentum_vol','video_rule','ridge','joint_ols']:
            z=summary[(summary['sample']==sample)&(summary.strategy==name)&(summary.cost_bps==5)].sort_values('risk_budget')
            ax.plot(z.risk_budget*100,z.sharpe,'o-',label=LABELS[name],color=colours[name])
        ax.set_xticks([10,15,16,20]);ax.set_xlabel('Reference risk budget percent');ax.set_ylabel('Excess return Sharpe');ax.set_title(title);ax.legend(fontsize=9,ncol=2)
        save(f,asset+'_risk_budgets',['analysis/trading_summary.csv'])

        z=pd.read_csv(DATA/f'cumulative_loss_improvement_{sample}.csv',index_col=0,parse_dates=True)
        f,ax=plt.subplots(figsize=(9,3.8),layout='constrained')
        for name in z:ax.plot(z.index,z[name],label=LABELS[name],color=colours[name])
        ax.axhline(0,color='#555555',lw=.8);ax.set_title(title);ax.set_ylabel('Cumulative MSPE improvement');ax.legend(ncol=2,fontsize=9);dates(ax)
        save(f,asset+'_forecast_loss',[f'analysis/cumulative_loss_improvement_{sample}.csv'])

    f,ax=plt.subplots(figsize=(9,3.8),layout='constrained')
    bands=[('Spot quote history','1975-01-02','2026-09-30'),('Five family target sample','1977-01-01','2025-10-31'),('Archived CPI release dates','1994-01-01','2026-09-30'),('Primary forecast evaluation','2004-03-01','2025-10-31')]
    for i,(label,start,end) in enumerate(bands):ax.plot(pd.to_datetime([start,end]),[i,i],lw=10,solid_capstyle='butt',color=['#9d7720','#245c9a','#12817b','#8b496e'][i])
    ax.set_yticks(range(4),[r[0] for r in bands]);ax.set_ylim(3.7,-.7);ax.set_title('Refinitiv spot data and evaluation windows');dates(ax)
    save(f,'spot_timeline',['audit/data_audit.json','protocol.json'])

    z=pd.read_csv(DATA/'implied_volatility_results.csv');z=z[(z.asset=='spot')&(z.hac_lags==12)]
    f,axes=plt.subplots(1,2,figsize=(9,3.5),sharey=True,layout='constrained')
    for ax,h in zip(axes,[3,6]):
        a=z[z.horizon==h].set_index('model').loc[['gvz_only','historical_only','gvz_given_historical']]
        b=a.effect_cumulative_per_training_sd
        ax.errorbar(b*100,np.arange(3),xerr=np.vstack([b-a.ci95_low,a.ci95_high-b])*100,fmt='o',capsize=4,color='#245c9a')
        ax.axvline(0,color='#777777',lw=.8);ax.set_yticks(range(3),['GVZ alone','Historical alone','GVZ controlling\nfor historical']);ax.set_title(str(h)+' month spot return horizon');ax.set_xlabel('Cumulative percentage points')
    axes[0].invert_yaxis();save(f,'spot_implied_effects',['analysis/implied_volatility_results.csv'])
    (ROOT/'figures/asset_figure_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Separated asset figures:',len(manifest))


if __name__=='__main__':main()
