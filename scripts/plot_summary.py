"""Generate a clean independent summary plot from recomputed metrics (not the archived layout)."""
import argparse
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(a.input);models=['Ridge80','Ridge160','Ring1','GeneUtility_B50'];sections=['GSM7437221','GSM7437222','GSM7437223','GSM7437224','GSM7437225','EXT_WT','EXT_KO'];labels=['Ctrl','D1','D3','D7','D7 hold-out','WT','KO'];colors=['#9FA7AC','#527692','#B96F59','#A88958']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained');x=np.arange(len(sections))
for ax,col,title in zip(axs,['MAE','Moran_abs_error','edge_retention'],['Expression error','Spatial autocorrelation error','Local contrast retention']):
    for i,(m,c) in enumerate(zip(models,colors)):
        y=d[d.model==m].set_index('section')[col].reindex(sections);ax.bar(x+(i-1.5)*.18,y,.17,label=m,color=c)
    ax.set_xticks(x,labels,rotation=45,ha='right');ax.set_title(title);ax.spines[['top','right']].set_visible(False)
axs[0].legend(frameon=False,fontsize=8)
for ext in ['pdf','svg','png']:fig.savefig(a.out/f'Archived_prediction_summary.{ext}',dpi=300)
