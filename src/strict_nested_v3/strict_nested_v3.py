"""New prespecified reconstruction, NOT historical Hard Gate. Full nesting of feature selection,
base fits and gate labels. No outer-section outcomes enter tuning or fitting. Real input only unless --synthetic-test.
"""
from pathlib import Path
import sys, argparse, json, hashlib
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, MultiTaskElasticNet
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reference_implementation'))
import immuassim_v2 as m
T=m.T; DEV=m.DEV

def build(ds,tr,te,seed,extra=False):
    assert te not in tr and tr
    genes=m.choose(ds,tr,80); assert len(genes)==80 and not set(T)&set(genes)
    Y=np.vstack([ds[s]['y'] for s in tr]); F={}
    for s in tr+[te]:
        d=ds[s]; x=m.design(ds,s,genes); F[s]={'x':x,'m1':m.gmean(d['a'],x)}
        if extra:
            rng=np.random.default_rng(seed+sum(map(ord,s))); F[s]['perm']=m.gmean(d['a'],x[rng.permutation(len(x))]); F[s]['rew']=m.gmean(m.rewire(d['a'],rng)[0],x); F[s]['r2']=m.gmean(d['a2'],x); F[s]['x2']=m.design(ds,s,m.choose(ds,tr,80,offset=80)); assert F[s]['x2'].shape[1]==80
    pred={}
    def fit(name,fn,est):
        z=np.vstack([fn(F[s]) for s in tr]); zz=fn(F[te]); pred[name]=m.fit_predict(est,z,Y,zz)
    ridge=lambda a=10:make_pipeline(StandardScaler(),Ridge(alpha=a))
    X=lambda f:f['x']; N=lambda f:np.hstack([f['x'],f['m1']]); fit('Ridge80',X,ridge()); fit('Ring1',N,ridge());
    if extra:
        fit('Ridge160',lambda f:np.hstack([f['x'],f['x2']]),ridge()); fit('RidgeDuplicatePenaltyMatched',lambda f:np.hstack([f['x'],f['x']]),ridge(20)); assert np.allclose(pred['Ridge80'],pred['RidgeDuplicatePenaltyMatched'],rtol=1e-7,atol=1e-8)
        for name,k in [('PermutedRing1','perm'),('RewiredRing1','rew'),('Ring2','r2')]: fit(name,lambda f,k=k:np.hstack([f['x'],f[k]]),ridge())
        # Fixed, prespecified hyperparameters: no test-guided model tuning; not a tuned SOTA contest.
        fit('ElasticNet',X,make_pipeline(StandardScaler(),MultiTaskElasticNet(alpha=.01,l1_ratio=.5,max_iter=3000,random_state=seed)))
        for name,fn in [('MLP80',X),('FixedMeanMLP160',N)]:fit(name,fn,make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(64,),alpha=.001,max_iter=300,early_stopping=False,random_state=seed)))
        z=np.vstack([X(F[s]) for s in tr]); pred['HistGB80']=np.maximum(np.column_stack([HistGradientBoostingRegressor(max_iter=100,random_state=seed).fit(z,Y[:,j]).predict(X(F[te])) for j in range(len(T))]),0)
        pred['TrainingMean']=np.broadcast_to(Y.mean(0),ds[te]['y'].shape).copy()
    return pred,m.route_features(F[te],ds[te]['a']),genes

def gate(ds,tr,te,seed,extra=False):
    assert len(tr)>=2 and te not in tr
    U=[]; Q=[]; D=[]; prov=[]
    for v in tr:
        inner=[s for s in tr if s!=v]; p,f,g=build(ds,inner,v,seed); y=ds[v]['y']; b,n=p['Ridge80'],p['Ring1']; U.append(abs(y-b)-abs(y-n)); D.append(m.edge_distortion(y,b,n,ds[v]['a'])); Q.append(f); prov.append(dict(stage='utility_inner',test=v,train=';'.join(inner),genes=';'.join(g)))
    q=np.vstack(Q); u=np.vstack(U); d=np.vstack(D); p,f,g=build(ds,tr,te,seed,extra); b,n=p['Ridge80'],p['Ring1']; prov.append(dict(stage='base_refit',test=te,train=';'.join(tr),genes=';'.join(g)))
    def learn(z,zz,target):return make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(z,target).predict(zz)
    scores={'SharedUtility':learn(q,f,u.mean(1)),'GeneUtility':learn(q,f,u),'StructureGeneUtility':learn(q,f,u-.5*d),'LowHeterogeneity':-f[:,3],'CorrectionMagnitude':np.mean(abs(n-b),1)}
    if extra:
        for j in range(q.shape[1]): scores['GeneUtilityDrop'+str(j)]=learn(np.delete(q,j,1),np.delete(f,j,1),u)
    masks={}
    if extra:
        for eta in [0.0,0.25,1.0,2.0]: scores[f'StructureEta{eta:g}']=learn(q,f,u-eta*d)
    budgets=[0,.1,.25,.5,.75,1.] if extra else [.5]
    def top(score,k):
        order=np.argsort(-score.ravel(),kind='stable'); mask=np.zeros(score.size,bool); mask[order[:k]]=True; return mask.reshape(score.shape)
    for budget in budgets:
        ns=int(np.ceil(budget*len(b)-1e-12)); K=ns*b.shape[1]
        for name,score in scores.items():
            mask=np.broadcast_to(top(score,ns)[:,None],b.shape).copy() if score.ndim==1 else top(score,K)
            assert mask.sum()==K
            key=f'{name}_B{int(budget*100)}'; masks[key]=mask; p[key]=np.where(mask,n,b)
        if extra:
            for rep in range(20):
                rng=np.random.default_rng(seed+1000*rep); mask=top(rng.random(b.shape),K); key=f'RandomGene_B{int(budget*100)}_r{rep}'; masks[key]=mask; p[key]=np.where(mask,n,b)
    return p,masks,prov

def run(ds,folds,out,seed,extra=False):
    out.mkdir(parents=True,exist_ok=False); rows=[]; programs=[]; prov=[]; policies=[]; coverage=[]; interfaces=[]; predfile=out/'predictions.csv.gz'; routefile=out/'routing_masks.csv.gz'
    candidates=['Ridge80','Ring1','SharedUtility_B50','GeneUtility_B50','StructureGeneUtility_B50']
    for tr,te,role in folds:
        assert te not in tr and len(tr)>=3
        inner_errors=[]
        for v in tr:
            inn=[s for s in tr if s!=v]; p,_,audit=gate(ds,inn,v,seed); inner_errors.append(np.stack([np.abs(p[k]-ds[v]['y']).mean(0) for k in candidates])); prov.extend(dict(outer=te,policy_validation=v,**z) for z in audit)
        E=np.mean(inner_errors,axis=0); sel=E.argmin(0); shared=E.mean(1).argmin(); p,masks,audit=gate(ds,tr,te,seed,extra); prov.extend(dict(outer=te,policy_validation='',**z) for z in audit)
        p['NestedGenePolicy']=np.column_stack([p[candidates[k]][:,j] for j,k in enumerate(sel)]); p['NestedSharedPolicy']=p[candidates[shared]]
        masks['Ridge80']=np.zeros_like(p['Ridge80'],dtype=bool); masks['Ring1']=np.ones_like(p['Ring1'],dtype=bool)
        masks['NestedGenePolicy']=np.column_stack([masks[candidates[k]][:,j] for j,k in enumerate(sel)]); masks['NestedSharedPolicy']=masks[candidates[shared]].copy()
        for j,k in enumerate(sel): policies.append(dict(section=te,gene=T[j],selected=candidates[k],shared=candidates[shared],**{f'inner_MAE_{key}':E[i,j] for i,key in enumerate(candidates)}))
        # Audit exclusion of outer outcome even from all inner utility model fits.
        assert all(te not in z['train'].split(';') for z in prov if z['outer']==te)
        y=ds[te]['y']; a=ds[te]['a']; bc=ds[te]['bc']; G=len(T); train_y=np.vstack([ds[s]['y'] for s in tr]);
        for name,q in p.items():
            for j,g in enumerate(T):
                e=q[:,j]-y[:,j]; rows.append(dict(role=role,section=te,seed=seed,model=name,gene=g,n=len(y),MAE=abs(e).mean(),RMSE=np.sqrt(np.mean(e*e)),**m.spatial(y[:,j],q[:,j],a)))
            for pn,gg in m.PROGRAMS.items():
                jj=[T.index(g) for g in gg]; mu=train_y[:,jj].mean(0); sd=train_y[:,jj].std(0); sd[sd==0]=1; ob=((y[:,jj]-mu)/sd).mean(1); pr=((q[:,jj]-mu)/sd).mean(1); programs.append(dict(role=role,section=te,model=name,program=pn,n_genes=len(jj),MAE=abs(ob-pr).mean(),RMSE=np.sqrt(np.mean((ob-pr)**2)),Spearman=m.safe_corr(m.spearmanr,ob,pr),**m.spatial(ob,pr,a)))
            pd.DataFrame(dict(role=role,section=te,model=name,barcode=np.repeat(bc,G),gene=np.tile(T,len(y)),observed=y.ravel(),predicted=q.ravel())).to_csv(predfile,mode='a',header=not predfile.exists(),index=False,compression='gzip')
        for name,mask in masks.items():
            coverage.append(dict(role=role,section=te,seed=seed,model=name,selected=int(mask.sum()),total=mask.size,coverage=mask.mean()))
            r,c=a.nonzero(); crossing=mask[r]!=mask[c]; pred=p[name]; err=np.abs((pred[r]-pred[c])-(y[r]-y[c])); base=p['Ridge80']; baseerr=np.abs((base[r]-base[c])-(y[r]-y[c])); ring=p['Ring1']; ringerr=np.abs((ring[r]-ring[c])-(y[r]-y[c]));
            for j,g in enumerate(T):
                z=crossing[:,j]; interfaces.append(dict(role=role,section=te,model=name,gene=g,n_directed_interface_edges=int(z.sum()),interface_error=err[z,j].mean() if z.any() else np.nan,baseline_same_edges=baseerr[z,j].mean() if z.any() else np.nan,ring_same_edges=ringerr[z,j].mean() if z.any() else np.nan))
            pd.DataFrame(dict(role=role,section=te,model=name,barcode=np.repeat(bc,G),gene=np.tile(T,len(y)),selected=mask.ravel().astype(int))).to_csv(routefile,mode='a',header=not routefile.exists(),index=False,compression='gzip')
        print('completed',te,role,flush=True)
    df=pd.DataFrame(rows); df.to_csv(out/'per_gene.csv',index=False); df.groupby(['role','seed','model'])[['MAE','RMSE','Moran_error','Edge_amp_error','Edge_diff_MAE']].mean().reset_index().to_csv(out/'aggregate.csv',index=False); pd.DataFrame(programs).to_csv(out/'program_recovery.csv',index=False); pd.DataFrame(prov).to_csv(out/'fold_provenance.csv',index=False); pd.DataFrame(policies).to_csv(out/'policy_selection.csv',index=False); pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False); pd.DataFrame(interfaces).to_csv(out/'interface_error.csv',index=False)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int,default=2026);ap.add_argument('--extra',action='store_true');ap.add_argument('--external',nargs='*',default=[]);ap.add_argument('--historical-exploratory',action='store_true');a=ap.parse_args(); assert not set(a.external)&set(DEV+[m.OLD]); assert len(set(a.external))==len(a.external)
    secs=DEV+a.external+([m.OLD] if a.historical_exploratory else []); ds={s:m.load(a.data,s) for s in secs}; folds=[([x for x in DEV if x!=s],s,'development') for s in DEV]+[(DEV,s,'external_candidate_unverified_independence') for s in a.external]+([(DEV,m.OLD,'historical_exploratory')] if a.historical_exploratory else []); run(ds,folds,a.out,a.seed,a.extra); (a.out/'metadata.json').write_text(json.dumps(dict(method='new_v3_not_historical',seed=a.seed,source=str(a.data),qc={s:ds[s]['qc'] for s in secs}),indent=2))
if __name__=='__main__': main()
