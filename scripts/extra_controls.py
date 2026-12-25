"""Additional controls (2026-12-07 revision; exploratory additions are labelled as such).

1. Spatial null controls with 10 independent randomizations each: permuted-neighbourhood and
   degree-preserving rewired-neighbourhood Ring1, refitted in every outer fold with the same
   80 genes, penalty and folds as Ring1.
2. Entry-level correction magnitude |yhatN - yhatB| as an additional, exploratory allocation rule,
   evaluated with the same frozen base predictions and matched gene-spot budgets as GeneUtility.
Usage: PYTHONPATH=scripts python scripts/extra_controls.py --data DATA --addon ADDON --out OUT --seed 2026
"""
import argparse, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '1')
sys.path[:0] = [str(ROOT / 'src' / p) for p in ('strict_nested_v3', 'reference_implementation')]
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import immuassim_v2 as m
from spatial_metrics import graph, metrics

T = m.T
LAB = {'GSM7437221': 'Control', 'GSM7437222': 'D1', 'GSM7437223': 'D3', 'GSM7437224': 'D7', 'GSM7437225': 'D7*', 'EXT_WT': 'WT', 'EXT_KO': 'KO'}


def topk(score, k):
    o = np.argsort(-score.ravel(), kind='stable'); msk = np.zeros(score.size, bool); msk[o[:k]] = True
    return msk.reshape(score.shape)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', type=Path, required=True); ap.add_argument('--addon', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--seed', type=int, default=2026); ap.add_argument('--draws', type=int, default=10)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    secs = m.DEV + [m.OLD, 'EXT_WT', 'EXT_KO']; ds = {s: m.load(a.data, s) for s in secs}
    evals = [([x for x in m.DEV if x != s], s) for s in m.DEV] + [(m.DEV, m.OLD), (m.DEV, 'EXT_WT'), (m.DEV, 'EXT_KO')]
    rows = []
    ridge = lambda: make_pipeline(StandardScaler(), Ridge(alpha=10))
    for tr, te in evals:
        genes = m.choose(ds, tr, 80); Y = np.vstack([ds[s]['y'] for s in tr]); y = ds[te]['y']
        X = {s: m.design(ds, s, genes) for s in tr + [te]}
        r, c, deg = graph(ds[te]['xy'])
        for kind in ('Permuted', 'Rewired'):
            for rep in range(a.draws):
                F = {}
                for s in tr + [te]:
                    rng = np.random.default_rng(a.seed + 7919 * rep + sum(map(ord, s)))
                    agg = m.gmean(ds[s]['a'], X[s][rng.permutation(len(X[s]))]) if kind == 'Permuted' else m.gmean(m.rewire(ds[s]['a'], rng)[0], X[s])
                    F[s] = np.hstack([X[s], agg])
                p = m.fit_predict(ridge(), np.vstack([F[s] for s in tr]), Y, F[te])
                for j, g in enumerate(T): rows.append(dict(section=LAB[te], control=f'{kind}Ring1', draw=rep, gene=g, **metrics(y[:, j], p[:, j], r, c, deg)))
        # exploratory entry-level magnitude rule on the frozen base predictions
        u = pd.read_csv(a.addon / f'utility_scores_{LAB[te].replace(chr(42), "star")}.csv.gz')
        bc = ds[te]['bc']; G = len(T)
        assert (u.barcode.to_numpy().reshape(-1, G)[:, 0] == bc).all() and (u.gene.to_numpy()[:G] == np.array(T)).all()
        B = u.pred_Ridge80.to_numpy().reshape(-1, G); N = u.pred_Ring1.to_numpy().reshape(-1, G)
        for name, sc in [('EntryMagnitude', np.abs(N - B)), ('GeneUtility_check', u.score_GeneUtility.to_numpy().reshape(-1, G))]:
            for budget in (0, .1, .25, .5, .75, 1.0):
                K = int(np.ceil(budget * len(B) - 1e-12)) * G; msk = topk(sc, K); q = np.where(msk, N, B)
                for j, g in enumerate(T): rows.append(dict(section=LAB[te], control=f'{name}_B{int(budget * 100)}', draw=0, gene=g, **metrics(y[:, j], q[:, j], r, c, deg)))
        print('done', te, flush=True)
    pd.DataFrame(rows).to_csv(a.out / 'Extra_Controls_Gene_Metrics.csv', index=False)


if __name__ == '__main__':
    main()
