"""New reference implementation; NOT historical ImmuAssim-ST. All targets masked jointly."""
import argparse, pathlib, json, time, hashlib
import numpy as np, pandas as pd
from scipy import sparse, io
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge, MultiTaskElasticNet
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
T='C1qa C1qb C1qc Tyrobp Spi1 P2ry12 Hexb Trem2 Apoe Stat2 Ifit3 Gfap Plp1 Slc17a7'.split()
DEV=['GSM7437221','GSM7437222','GSM7437223','GSM7437224']; OLD='GSM7437225'

def load(root,s):
    p=root/s
    def locate(names):
        for n in names:
            if (p/n).exists(): return p/n
        raise FileNotFoundError(f'{p}: {names}')
    mat=io.mmread(locate(['matrix.mtx.gz','matrix.mtx'])).tocsr().T
    genes=pd.read_csv(locate(['features.tsv.gz','features.tsv','genes.tsv.gz','genes.tsv']),sep='\t',header=None,dtype=str).iloc[:,1].tolist()
    bc=pd.read_csv(locate(['barcodes.tsv.gz','barcodes.tsv']),sep='\t',header=None,dtype=str)[0]
    c=pd.read_csv(locate(['tissue_positions_list.csv','tissue_positions.csv','spatial/tissue_positions_list.csv','spatial/tissue_positions.csv']),header=None)
    if str(c.iloc[0,0]).lower()=='barcode': c=c.iloc[1:]
    c.columns=['barcode','in_tissue','array_row','array_col','pixel_row','pixel_col']; c=c.set_index('barcode').reindex(bc)
    ok=pd.to_numeric(c.in_tissue,errors='coerce').eq(1).to_numpy(); c=c.loc[ok]; mat=mat[ok]
    if mat.shape[1]!=len(genes): raise ValueError('matrix/features mismatch')
    # Collapse duplicate gene symbols before masking; all occurrences of target symbols excluded.
    unique=sorted(set(genes)); ix={g:i for i,g in enumerate(unique)}
    mat=mat@sparse.csr_matrix((np.ones(len(genes)),(np.arange(len(genes)),[ix[g] for g in genes])),shape=(len(genes),len(unique)))
    if not set(T)<=set(unique): raise ValueError(f'missing targets {set(T)-set(unique)}')
    ti=[ix[g] for g in T]; non=[i for i,g in enumerate(unique) if g not in T]; den=np.asarray(mat[:,non].sum(1)).ravel(); keep=den>0
    c=c.iloc[np.flatnonzero(keep)]; mat=mat[keep]; den=den[keep]
    x=mat.multiply((1e4/den)[:,None]).tocsr(); x.data=np.log1p(x.data)
    xy=c[['array_row','array_col']].astype(int).to_numpy(); pos={tuple(v):i for i,v in enumerate(xy)}; assert len(pos)==len(xy)
    edges=[(i,pos[(r+dr,col+dc)]) for i,(r,col) in enumerate(xy) for dr,dc in [(0,2),(0,-2),(1,1),(1,-1),(-1,1),(-1,-1)] if (r+dr,col+dc) in pos]
    a=sparse.csr_matrix((np.ones(len(edges)),tuple(np.array(edges,dtype=int).T) if edges else ([],[])),shape=(len(xy),len(xy)))
    return dict(x=x,genes=unique,ix=ix,y=x[:,ti].toarray(),a=a,xy=xy,bc=c.index.to_numpy())

def mean(a,x):
    d=np.asarray(a.sum(1)).ravel(); m=(a@x)/np.maximum(d,1)[:,None]; m[d==0]=x[d==0]; return m

def choose(ds,train):
    # New prespecified training-only variance ranking, equal section weights.
    shared=set.intersection(*(set(ds[s]['genes']) for s in train))-set(T)
    g=sorted(shared); scores=[]
    for s in train:
        a=ds[s]['x'][:,[ds[s]['ix'][v] for v in g]]; mu=np.asarray(a.mean(0)).ravel(); scores.append(np.asarray(a.power(2).mean(0)).ravel()-mu**2)
    return [g[i] for i in np.argsort(-np.mean(scores,0),kind='stable')[:80]]

def prepare(ds,train,test,seed):
    g=choose(ds,train); assert len(g)==80 and not set(g)&set(T)
    f={}
    for s in train+[test]:
        d=ds[s]; x=d['x'][:,[d['ix'][v] for v in g]].toarray(); a=d['a']; m=mean(a,x); rng=np.random.default_rng(seed)
        f[s]=(x,m,mean(a,m),mean(a,x[rng.permutation(len(x))]))
    return g,f

def features(x,m,a):
    return np.column_stack([x.mean(1),x.std(1),(x==0).mean(1),np.mean(abs(x-m),1),np.sqrt(np.mean((x-m)**2,1)),np.asarray(a.sum(1)).ravel()])

def base(ds,train,test,seed,extra=False):
    g,f=prepare(ds,train,test,seed); y=np.vstack([ds[s]['y'] for s in train]); out={}; timings={}
    def fit(name,design,model):
        t=time.perf_counter(); z=np.vstack([design(f[s]) for s in train]); zz=design(f[test]); model.fit(z,y); out[name]=np.maximum(model.predict(zz),0); timings[name]=time.perf_counter()-t
    ridge=lambda: make_pipeline(StandardScaler(),Ridge(alpha=10))
    fit('Ridge',lambda f:f[0],ridge()); fit('Ring1',lambda f:np.hstack(f[:2]),ridge())
    if extra:
        fit('Ring2_walk',lambda f:np.hstack([f[0],f[2]]),ridge()); fit('PermutedRing1',lambda f:np.hstack([f[0],f[3]]),ridge()); fit('Ridge_duplicate_matched',lambda f:np.hstack([f[0],f[0]])/np.sqrt(2),make_pipeline(StandardScaler(),Ridge(alpha=20)))
        fit('ElasticNet',lambda f:f[0],make_pipeline(StandardScaler(),MultiTaskElasticNet(alpha=.01,l1_ratio=.5,max_iter=3000,random_state=seed)))
        fit('MLP',lambda f:f[0],make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(64,),max_iter=150,random_state=seed)))
        t=time.perf_counter(); z=np.vstack([f[s][0] for s in train]); out['HistGB']=np.maximum(np.column_stack([HistGradientBoostingRegressor(max_iter=100,random_state=seed).fit(z,y[:,j]).predict(f[test][0]) for j in range(len(T))]),0); timings['HistGB']=time.perf_counter()-t
        out['TrainingMean']=np.broadcast_to(y.mean(0),ds[test]['y'].shape).copy()
    x,m,*_=f[test]; return g,out,features(x,m,ds[test]['a']),timings

def structural(y,p,a):
    r,c=a.nonzero(); z=y-y.mean(); w=p-p.mean(); n=len(y)
    def mor(v): return n/len(r)*np.sum(v[r]*v[c])/np.sum(v*v) if len(r) and np.sum(v*v)>0 else np.nan
    ey=np.mean(abs(y[r]-y[c])) if len(r) else np.nan; ep=np.mean(abs(p[r]-p[c])) if len(r) else np.nan
    return mor(z),mor(w),abs(mor(z)-mor(w)),ey,ep,abs(ep-ey),np.mean(abs((p[r]-p[c])-(y[r]-y[c]))) if len(r) else np.nan

def run(ds,folds,output,seed,extra):
    rows=[]; prog=[]; timing=[]; feat=[]; routes=[]
    output.mkdir(parents=True,exist_ok=True)
    predpath=output/'predictions.csv.gz'; predpath.unlink(missing_ok=True)
    for train,test,role in folds:
        # Nested held-out sections generate gate labels; outer test targets never used in training.
        U=[]; F=[]
        for v in train:
            _,p,f,_=base(ds,[s for s in train if s!=v],v,seed)
            y=ds[v]['y']; U.append(np.mean(abs(y-p['Ridge'])-abs(y-p['Ring1']),1)); F.append(f)
        g,p,f,tm=base(ds,train,test,seed,extra); y=ds[test]['y']; a=ds[test]['a']; b=p['Ridge']; n=p['Ring1']; q=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(np.vstack(F),np.concatenate(U)).predict(f)
        for gene in g: feat.append((role,test,gene))
        scores={'UtilityGate':q,'RandomGate':np.random.default_rng(seed).random(len(y)),'LowHeterogeneityGate':-f[:,3],'CorrectionMagnitudeGate':np.mean(abs(n-b),1)}
        for name,score in scores.items():
            order=np.argsort(-score,kind='stable')
            for cov in [.1,.25,.5,.75,1.]:
                k=int(np.ceil(cov*len(y))); mask=np.zeros(len(y),bool); mask[order[:k]]=True; key=f'{name}_{int(cov*100)}'; p[key]=np.where(mask[:,None],n,b)
                routes.extend((role,test,seed,key,str(bc),float(sc),int(sel)) for bc,sc,sel in zip(ds[test]['bc'],score,mask))
        for name,v in p.items():
            for j,gene in enumerate(T):
                e=v[:,j]-y[:,j]; st=structural(y[:,j],v[:,j],a); rows.append((role,test,seed,name,gene,len(y),np.mean(abs(e)),np.sqrt(np.mean(e*e)),*st))
            for name2,gg in {'Complement_myeloid':['C1qa','C1qb','C1qc','Tyrobp','Trem2','Hexb'],'Astroglial_lipid':['Gfap','Apoe'],'Interferon':['Stat2','Ifit3'],'Myelin':['Plp1'],'Neuronal':['Slc17a7']}.items():
                jj=[T.index(g) for g in gg]; obs=y[:,jj].mean(1); pr=v[:,jj].mean(1); prog.append((role,test,seed,name,name2,np.mean(abs(obs-pr)),spearmanr(obs,pr).statistic))
            pd.DataFrame({'role':role,'section':test,'seed':seed,'model':name,'barcode':np.repeat(ds[test]['bc'],len(T)),'gene':np.tile(T,len(y)),'observed':y.ravel(),'predicted':v.ravel()}).to_csv(predpath,index=False,mode='a',header=not predpath.exists(),compression='gzip')
        timing.extend((role,test,seed,k,v) for k,v in tm.items()); print('finished',role,test,flush=True)
    output.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(rows,columns='role section seed model gene n MAE RMSE Moran_observed Moran_predicted Moran_error Edge_observed Edge_predicted Edge_amplitude_error Edge_difference_MAE'.split()); df.to_csv(output/'per_gene.csv',index=False); df.groupby(['role','seed','model'])[['MAE','RMSE','Moran_error','Edge_amplitude_error','Edge_difference_MAE']].mean().reset_index().to_csv(output/'aggregate.csv',index=False)
    pd.DataFrame(prog,columns='role section seed model program MAE Spearman'.split()).to_csv(output/'program_recovery.csv',index=False)
    pd.DataFrame(routes,columns='role section seed model barcode score selected'.split()).to_csv(output/'routing.csv.gz',index=False)
    pd.DataFrame(timing,columns='role section seed model fit_predict_seconds'.split()).to_csv(output/'timing_partial.csv',index=False)
    pd.DataFrame(feat,columns=['role','section','gene']).to_csv(output/'features.csv',index=False)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=pathlib.Path,required=True); p.add_argument('--out',type=pathlib.Path,required=True); p.add_argument('--seed',type=int,default=2026); p.add_argument('--extra',action='store_true'); p.add_argument('--external',nargs='*',default=[]); p.add_argument('--historical-exploratory',action='store_true'); a=p.parse_args()
    sections=DEV+([OLD] if a.historical_exploratory else [])+a.external; assert len(set(sections))==len(sections)
    ds={s:load(a.data,s) for s in sections}; folds=[([v for v in DEV if v!=s],s,'development') for s in DEV]+[(DEV,s,'external_candidate') for s in a.external]+([(DEV,OLD,'historical_exploratory')] if a.historical_exploratory else [])
    run(ds,folds,a.out,a.seed,a.extra)
    (a.out/'run.json').write_text(json.dumps({'implementation':'new_reference_not_historical','seed':a.seed,'sections':{s:len(ds[s]['y']) for s in sections},'external_requires_provenance_verification':True},indent=2))
if __name__=='__main__': main()
