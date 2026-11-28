"""Scientific figures from linked numerical exports."""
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
from matplotlib.ticker import PercentFormatter

DATA=ROOT/'analysis';OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.labelsize':10,
 'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.17,'savefig.facecolor':'white'})
COLORS=dict(buy_hold='#9d7720',vol_only='#607d8b',momentum_vol='#12817b',video_rule='#8b496e',joint_ols='#bd5e38',ridge='#245c9a',historical_mean='#555555',equal_combination='#54a1b5',training_selected='#6765a7')
LABELS=dict(buy_hold='Gold buy and hold',vol_only='Volatility sizing',momentum_vol='Momentum and volatility sizing',video_rule='Momentum policy and volatility',joint_ols='Joint OLS',ridge='Ridge',historical_mean='Historical mean',equal_combination='Equal combination',training_selected='Training selected')
FAMILIES=['momentum','volatility','policy','reserves','inflation']
manifest=[]

def save(fig,name,sources,description):
    fig.savefig(OUT/(name+'.png'),dpi=250,bbox_inches='tight')
    fig.savefig(OUT/(name+'.svg'),bbox_inches='tight')
    plt.close(fig)
    manifest.append(dict(name=name,sources=sources,description=description))

def main():
    fig,ax=plt.subplots(figsize=(10,4.2),layout='constrained')
    bands=[('Spot quote history','1975-01-02','2026-09-30'),('Five family target sample','1977-01-01','2025-10-31'),('Archived CPI release dates','1994-01-01','2026-09-30'),('Primary forecast evaluation','2004-03-01','2025-10-31'),('GLD forecast evaluation','2015-01-01','2025-10-31')]
    for i,(label,start,end) in enumerate(bands):
        ax.plot(pd.to_datetime([start,end]),[i,i],lw=10,solid_capstyle='butt',color=['#9d7720','#245c9a','#12817b','#8b496e','#607d8b'][i])
    ax.set_yticks(range(len(bands)),[x[0] for x in bands]);ax.invert_yaxis();ax.set_ylim(4.7,-.7)
    ax.xaxis.set_major_locator(mdates.YearLocator(10));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'));ax.set_title('Data availability and historical forecast evaluation');ax.set_xlabel('Calendar year')
    save(fig,'figure_01_timeline',['audit/data_audit.json','protocol.json'],'Availability dates do not define economic regimes')
    coefficients=pd.read_csv(DATA/'univariate_coefficients.csv')
    a=coefficients[(coefficients['sample']=='spot_release_verified')&(coefficients.hac_lags==6)].set_index('family').loc[FAMILIES]
    eq=pd.read_csv(DATA/'equivalence_tests.csv');b=eq[(eq['sample']=='spot_release_verified')&(eq.bound==.001)].set_index('family').loc[['reserves','inflation']]
    fig,axes=plt.subplots(1,2,figsize=(10,4.1),gridspec_kw={'width_ratios':[1.05,1]},layout='constrained')
    for ax,frame,low,high,title in [(axes[0],a,'ci95_low','ci95_high','Individual return effects and 95% intervals'),(axes[1],b,'ci90_low','ci90_high','Equivalence assessment and 90% intervals')]:
        beta=frame.effect_per_training_sd if 'effect_per_training_sd' in frame else frame.beta
        if ax is axes[1]:
            ax.axvspan(-20,20,color='#f6e9cf');ax.axvspan(-10,10,color='#dbe8ee');ax.set_xlim(-75,75)
        ax.errorbar(beta*1e4,np.arange(len(frame)),xerr=np.vstack([(beta-frame[low])*1e4,(frame[high]-beta)*1e4]),fmt='o',color='#245c9a',capsize=4)
        ax.axvline(0,color='#555555',lw=.8);ax.set_yticks(range(len(frame)),[s.title() for s in frame.index]);ax.invert_yaxis();ax.set_xlabel('Monthly basis points per initial training SD');ax.set_title(title)
    save(fig,'figure_02_effects_equivalence',['analysis/univariate_coefficients.csv','analysis/equivalence_tests.csv'],'Primary coefficients and prespecified equivalence bands')
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),layout='constrained')
    for ax,method in zip(axes,['pearson','spearman']):
        corr=pd.read_csv(DATA/f'correlation_spot_release_verified_{method}.csv',index_col=0)
        im=ax.imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r');ax.grid(False)
        ax.set_xticks(range(5),[x.title() for x in FAMILIES],rotation=40,ha='right');ax.set_yticks(range(5),[x.title() for x in FAMILIES]);ax.set_title(method.title()+' predictor correlation')
        for i in range(5):
            for j in range(5):ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',color='white' if abs(corr.iloc[i,j])>.6 else '#172b37',fontsize=9)
    fig.colorbar(im,ax=axes,shrink=.75)
    save(fig,'figure_03_dependence',['analysis/correlation_spot_release_verified_pearson.csv','analysis/correlation_spot_release_verified_spearman.csv'],'Dependence between predictor families in the primary inference sample')
    feature=pd.read_csv(ROOT/'audit/features_spot.csv',index_col=0,parse_dates=True).loc['1976-12-31':]
    profile=pd.read_csv(DATA/'unknown_break_profile.csv')
    regimes=json.loads((DATA/'regime_summary.json').read_text())
    fig,axes=plt.subplots(3,1,figsize=(10,7.0),layout='constrained')
    axes[0].plot(feature.index,feature.price,color='#9d7720');axes[0].set_yscale('log');axes[0].set_ylabel('USD per ounce');axes[0].set_title('Gold level for historical context only')
    axes[1].plot(feature.index,feature.vol,color='#245c9a');axes[1].yaxis.set_major_formatter(PercentFormatter(1));axes[1].set_ylabel('Annualized volatility');axes[1].set_title('EWMA risk and descriptive mean variance break dates')
    for date in regimes['bic_selections'][1]['dates']:
        for ax in axes[:2]:ax.axvline(pd.Timestamp(date+'-01'),color='#8b496e',ls=':',lw=1.2)
    axes[2].plot(pd.to_datetime(profile.date),profile.wald,color='#245c9a');axes[2].axhline(regimes['unknown_single_break']['critical95'],color='#8b496e',ls='--',label='Bootstrap 95% search threshold')
    axes[2].set_ylabel('Joint Wald statistic');axes[2].set_title('Unknown coefficient break search');axes[2].legend(fontsize=9)
    save(fig,'figure_04_regimes',['audit/features_spot.csv','analysis/unknown_break_profile.csv','analysis/regime_summary.json'],'Price context, risk segmentation and separately calibrated coefficient stability search')
    fig,axes=plt.subplots(2,1,figsize=(10,5.7),layout='constrained')
    for ax,sample,title in zip(axes,['spot_release_verified','gld'],['Primary spot evaluation from March 2004','GLD evaluation from January 2015']):
        f=pd.read_csv(DATA/f'cumulative_loss_improvement_{sample}.csv',index_col=0,parse_dates=True)
        for name in f:ax.plot(f.index,f[name],label=LABELS[name],color=COLORS[name])
        ax.axhline(0,color='#555555',lw=.8);ax.set_title(title);ax.set_ylabel('Cumulative MSPE improvement')
    axes[0].legend(ncol=2,fontsize=9)
    save(fig,'figure_05_forecast_loss',['analysis/cumulative_loss_improvement_spot_release_verified.csv','analysis/cumulative_loss_improvement_gld.csv'],'Positive values indicate improvement over the historical mean')
    fig,axes=plt.subplots(2,2,figsize=(10,6.3),sharex='col',gridspec_kw={'height_ratios':[1.7,1]},layout='constrained')
    names=['buy_hold','vol_only','momentum_vol','video_rule','ridge']
    for col,(sample,title) in enumerate([('spot_release_verified','Primary spot evaluation'),('gld','GLD evaluation')]):
        wealth=pd.read_csv(DATA/f'wealth_{sample}.csv',index_col=0,parse_dates=True)
        for name in names:
            axes[0,col].plot(wealth.index,wealth[name],color=COLORS[name],label=LABELS[name]);axes[1,col].plot(wealth.index,wealth[name]/wealth[name].cummax()-1,color=COLORS[name])
        axes[0,col].set_yscale('log');axes[0,col].set_title(title);axes[0,col].set_ylabel('Wealth from one unit');axes[1,col].yaxis.set_major_formatter(PercentFormatter(1));axes[1,col].set_ylabel('Drawdown')
    axes[0,0].legend(fontsize=8)
    save(fig,'figure_06_wealth_drawdown',['analysis/wealth_spot_release_verified.csv','analysis/wealth_gld.csv'],'Net wealth and daily drawdown under 16% reference risk budget and5bps costs')
    summary=pd.read_csv(DATA/'trading_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),layout='constrained')
    for ax,sample,title in zip(axes,['spot_release_verified','gld'],['Primary spot evaluation','GLD evaluation']):
        for name in names+['joint_ols']:
            f=summary[(summary['sample']==sample)&(summary.strategy==name)&(summary.cost_bps==5)].sort_values('risk_budget')
            ax.plot(f.risk_budget*100,f.sharpe,'o-',label=LABELS[name],color=COLORS[name])
        ax.set_xticks([10,15,16,20]);ax.set_xlabel('Reference risk budget percent');ax.set_ylabel('Excess return Sharpe');ax.set_title(title)
    axes[0].legend(fontsize=8)
    save(fig,'figure_07_risk_budgets',['analysis/trading_summary.csv'],'All prespecified budgets, no selected optimum')
    rolling=pd.read_csv(DATA/'rolling_correlation_spot_release_verified.csv',index_col=0,parse_dates=True)
    fig,axes=plt.subplots(2,1,figsize=(10,5.2),layout='constrained')
    for ax,names in zip(axes,[['momentum__volatility','momentum__policy','volatility__policy'],['policy__inflation','reserves__inflation','policy__reserves']]):
        for name in names:ax.plot(rolling.index,rolling[name],label=name.replace('__',' and '))
        ax.set_ylim(-1,1);ax.axhline(0,color='#555555',lw=.8);ax.set_ylabel('60 month Pearson correlation');ax.legend(ncol=3,fontsize=8)
    save(fig,'figure_08_rolling_dependence',['analysis/rolling_correlation_spot_release_verified.csv'],'Selected rolling correlations with all pair exports retained')
    previous=OUT/'figure_manifest.json'
    if previous.exists():
        manifest.extend(r for r in json.loads(previous.read_text()) if r.get('name') in ['figure_09_monitoring','figure_10_horizon','figure_11_implied_volatility','figure_12_tenor_horizon'])
    (OUT/'figure_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Figures generated',len(manifest))

if __name__=='__main__':main()
