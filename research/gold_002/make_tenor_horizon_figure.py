"""Scientific figure from verified duration-matched aggregate coefficients."""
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


def main():
    data=pd.read_csv(ROOT/'analysis/tenor_horizon_tests.csv')
    data=data[(data.asset=='spot')&(data.hac_lags==12)]
    names=['calendar_date','month_end','quote_anchored']
    labels=['Signal date horizon','Month end horizon','Quote date horizon']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.grid':True,'grid.alpha':.17})
    fig,axes=plt.subplots(1,2,figsize=(10,3.3),sharey=True,layout='constrained')
    for ax,h in zip(axes,[3,6]):
        z=data[data.horizon==h].set_index('endpoint').loc[names]
        b=z.effect
        ax.errorbar(b*100,np.arange(3),xerr=np.vstack([b-z.ci95_low,z.ci95_high-b])*100,
                    fmt='o',capsize=4,color='#245c9a')
        ax.axvline(0,color='#777777',lw=.8)
        ax.set_yticks(np.arange(3),labels)
        ax.set_title(f'{h} month IV and {h} month return')
        ax.set_xlabel('Cumulative percentage points')
    axes[0].invert_yaxis()
    for suffix in ['png','svg']:
        fig.savefig(ROOT/'figures'/f'figure_12_tenor_horizon.{suffix}',dpi=250,bbox_inches='tight')
    plt.close(fig)
    path=ROOT/'figures/figure_manifest.json'
    records=[r for r in json.loads(path.read_text()) if r.get('name')!='figure_12_tenor_horizon']
    records.append(dict(name='figure_12_tenor_horizon',sources=['analysis/tenor_horizon_tests.csv','tenor_horizon_addendum.json'],
                        description='Matched tenor primary spot cumulative return effects and unadjusted HAC12 intervals under three endpoint definitions'))
    path.write_text(json.dumps(records,indent=2))
    print('Duration-matched tenor figure generated')


if __name__=='__main__':main()
