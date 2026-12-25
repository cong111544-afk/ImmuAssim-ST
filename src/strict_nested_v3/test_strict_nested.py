from strict_nested_v3 import *
import tempfile
from test_v2 import write_section
with tempfile.TemporaryDirectory() as td:
 root=Path(td); rng=np.random.default_rng(1)
 for s in DEV: write_section(root,s,rng,n_side=4,extra_genes=180)
 ds={s:m.load(root,s) for s in DEV}; tr=DEV[:3]; te=DEV[3]; p,mask,audit=gate(ds,tr,te,7)
 assert all(te not in a['train'].split(';') for a in audit)
 assert mask['GeneUtility_B50'].sum()==mask['SharedUtility_B50'].sum()
 orig={k:v.copy() for k,v in p.items()}; ds[te]['y']+=1000; new,_,_=gate(ds,tr,te,7)
 assert all(np.allclose(orig[k],new[k]) for k in orig)
 ds[te]['y']-=1000
 run(ds,[(tr,te,'SYNTHETIC_ONLY')],root/'out',7)
 assert (root/'out/fold_provenance.csv').exists()
 print('PASS: outer target perturbation invariance; matched gene-spot budgets; nested training provenance; output schema. Synthetic software tests only.')
