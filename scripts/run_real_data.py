"""Run the original strict nested algorithm and independent frozen evaluation."""
import argparse,sys,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(key,'1')
sys.path[:0]=[str(ROOT/'src'/p) for p in ('strict_nested_v3','reference_implementation')]
import numpy as np
import pandas as pd
import immuassim_v2 as m
import strict_nested_v3 as sn
from spatial_metrics import graph,metrics

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--data',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int,default=2026);a=ap.parse_args()
    ds={s:m.load(a.data,s) for s in m.DEV+[m.OLD,'EXT_WT','EXT_KO']}
    man=pd.read_csv(ROOT/'docs/provenance/Dataset_Manifest.csv').set_index('sample')
    for s,d in ds.items():
        sample={'EXT_WT':'GSM8941356','EXT_KO':'GSM8941355'}.get(s,s)
        assert d['qc']['spots']==man.loc[sample,'spots'] and d['qc']['edges']==man.loc[sample,'directed_ring1_edges'], f'{s}: input differs from archived geometry'
    a.out.mkdir(parents=True,exist_ok=False)
    folds=[([x for x in m.DEV if x!=s],s,'development') for s in m.DEV]+[(m.DEV,m.OLD,'historical_same_study_holdout')]
    sn.run({s:ds[s] for s in m.DEV+[m.OLD]},folds,a.out/'GSE233814_strict_nested',a.seed,extra=True)
    rows=[];coverage=[];audit=[];external=a.out/'external_predictions.csv.gz'
    for e in ('EXT_WT','EXT_KO'):
        p,masks,prov=sn.gate(ds,m.DEV,e,a.seed,extra=True)
        assert all(e not in z['train'].split(';') for z in prov)
        audit.extend(dict(section=e,**z) for z in prov)
        d=ds[e];r,c,deg=graph(d['xy']);y=d['y'];n=len(y);G=len(m.T)
        for model,q in p.items():
            for j,g in enumerate(m.T):rows.append(dict(section=e,model=model,gene=g,**metrics(y[:,j],q[:,j],r,c,deg)))
            selected=masks.get(model)
            if selected is not None:coverage.append(dict(section=e,model=model,selected=int(selected.sum()),total=selected.size,coverage=float(selected.mean())))
            pd.DataFrame(dict(section=e,model=model,barcode=np.repeat(d['bc'],G),gene=np.tile(m.T,n),array_row=np.repeat(d['xy'][:,0],G),array_col=np.repeat(d['xy'][:,1],G),observed=y.ravel(),predicted=q.ravel(),selected=selected.ravel().astype(int) if selected is not None else -1)).to_csv(external,mode='a',header=not external.exists(),index=False,compression='gzip')
    pd.DataFrame(rows).to_csv(a.out/'external_gene_metrics.csv',index=False)
    pd.DataFrame(coverage).to_csv(a.out/'external_coverage.csv',index=False)
    pd.DataFrame(audit).to_csv(a.out/'external_fold_provenance.csv',index=False)
    (a.out/'qc.json').write_text(json.dumps({s:d['qc'] for s,d in ds.items()},indent=2))
if __name__=='__main__':main()
