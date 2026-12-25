"""Synthetic integration test only. No scientific outputs are saved."""
import tempfile, pathlib, numpy as np, pandas as pd
from scipy import io,sparse
from benchmark import DEV,T,load,run
rng=np.random.default_rng(10)
with tempfile.TemporaryDirectory() as td:
    root=pathlib.Path(td); genes=T+[f'Gene{i}' for i in range(90)]
    for s in DEV:
        p=root/s;p.mkdir(); n=30; counts=rng.poisson(3,(len(genes),n)); io.mmwrite(p/'matrix.mtx',sparse.coo_matrix(counts)); pd.DataFrame({'id':range(len(genes)),'symbol':genes}).to_csv(p/'features.tsv',sep='\t',header=False,index=False)
        b=[f'BC{i}' for i in range(n)]; pd.Series(b).to_csv(p/'barcodes.tsv',header=False,index=False); pd.DataFrame([[v,1,i//6,2*(i%6)+(i//6)%2,0,0] for i,v in enumerate(b)]).to_csv(p/'tissue_positions_list.csv',header=False,index=False)
    ds={s:load(root,s) for s in DEV}; run(ds,[([v for v in DEV if v!=s],s,'SYNTHETIC_TEST_ONLY') for s in DEV],root/'out',2026,False)
    a=pd.read_csv(root/'out/aggregate.csv'); assert len(a)==22; assert np.isfinite(a.MAE).all(); assert len(pd.read_csv(root/'out/per_gene.csv'))==4*22*14
    r=pd.read_csv(root/'out/routing.csv.gz'); assert all(g.selected.sum()==int(np.ceil(int(m.rsplit('_',1)[1])/100*len(g))) for (_,m),g in r.groupby(['section','model']))
    print('PASS: synthetic loader, nested cross-fit, all budgets, predictions, aggregate metrics, program recovery. No scientific results retained.')
