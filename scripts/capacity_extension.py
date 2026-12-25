"""Regenerate 160/240/320-feature capacity controls using training-only selection."""
import argparse,sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src/reference_implementation'));import immuassim_v2 as m
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--data',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
ds={s:m.load(a.data,s) for s in m.DEV+[m.OLD]};rows=[]
for tr,te in [([x for x in m.DEV if x!=s],s) for s in m.DEV]+[(m.DEV,m.OLD)]:
    genes=[m.choose(ds,tr,80,offset=80*k) for k in range(4)];F={}
    for s in tr+[te]:
        f={f'x{k+1}':m.design(ds,s,g) for k,g in enumerate(genes)};f.update(m1=m.gmean(ds[s]['a'],f['x1']),m2=m.gmean(ds[s]['a'],f['x2']));F[s]=f
    Y=np.vstack([ds[s]['y'] for s in tr]);specs={'Ridge160':['x1','x2'],'Ring1':['x1','m1'],'Ridge240':['x1','x2','x3'],'Ring1_plus160':['x1','x2','m1'],'Ridge320':['x1','x2','x3','x4'],'Ring1_160all':['x1','x2','m1','m2']}
    for name,keys in specs.items():
        z=lambda s:np.hstack([F[s][k] for k in keys]);p=np.maximum(make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(np.vstack([z(s) for s in tr]),Y).predict(z(te)),0)
        rows.extend(dict(section=te,role='holdout' if te==m.OLD else 'dev',model=name,gene=g,MAE=np.abs(p[:,j]-ds[te]['y'][:,j]).mean()) for j,g in enumerate(m.T))
a.out.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(a.out,index=False)
