"""Prediction errors and row-standardized spatial metrics."""
import numpy as np
OFFSETS=((0,2),(0,-2),(1,1),(1,-1),(-1,1),(-1,-1))
MODELS=('Ridge80','Ridge160','Ring1','GeneUtility_B50','StructureGeneUtility_B50','SharedUtility_B50')
def graph(xy):
    lookup={tuple(p):i for i,p in enumerate(xy)}
    if len(lookup)!=len(xy): raise ValueError('Duplicate spatial coordinates')
    edges=np.array([(i,lookup[(r+dr,c+dc)]) for i,(r,c) in enumerate(xy) for dr,dc in OFFSETS if (r+dr,c+dc) in lookup],dtype=int).reshape(-1,2)
    r,c=edges.T; degree=np.bincount(r,minlength=len(xy))
    return r,c,degree

def metrics(y,p,r,c,degree):
    def moran(v):
        z=v-v.mean(); den=z@z
        if not len(r) or den==0:return np.nan
        w=1/degree[r]
        return len(v)/w.sum()*np.sum(w*z[r]*z[c])/den
    ob=y[r]-y[c]; pr=p[r]-p[c]; a=np.mean(abs(ob)); b=np.mean(abs(pr)); my,mp=moran(y),moran(p)
    return dict(MAE=np.mean(abs(y-p)),RMSE=np.sqrt(np.mean((y-p)**2)),Moran_obs=my,Moran_pred=mp,Moran_abs_error=abs(my-mp),edge_amp_obs=a,edge_amp_pred=b,edge_retention=b/a if a>0 else np.nan,edge_amp_abs_error=abs(b-a),edge_diff_MAE=np.mean(abs(ob-pr)))

