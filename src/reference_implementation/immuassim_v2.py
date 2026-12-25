"""ImmuAssim-ST reference implementation v2 (2026-11-28).

New reference implementation, NOT the historical frozen ImmuAssim-ST and NOT the historical Hard Gate.
Changes relative to code/benchmark.py (v1) are listed in docs/CHANGES_v2.md.

Information setting: reference-free, within-section masked-gene prediction.
All 14 targets are masked jointly from predictors and from the library-size denominator.
"""
import argparse, json, pathlib, time, hashlib, platform, sys, tracemalloc
import numpy as np, pandas as pd
from scipy import sparse, io
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import Ridge, MultiTaskElasticNet
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

T = 'C1qa C1qb C1qc Tyrobp Spi1 P2ry12 Hexb Trem2 Apoe Stat2 Ifit3 Gfap Plp1 Slc17a7'.split()
DEV = ['GSM7437221', 'GSM7437222', 'GSM7437223', 'GSM7437224']
OLD = 'GSM7437225'
BUDGETS = [0.0, 0.10, 0.25, 0.50, 0.75, 1.0]
RING1 = [(0, 2), (0, -2), (1, 1), (1, -1), (-1, 1), (-1, -1)]
RING2 = [(0, 4), (0, -4), (1, 3), (1, -3), (-1, 3), (-1, -3), (2, 2), (2, -2), (-2, 2), (-2, -2), (2, 0), (-2, 0)]
PROGRAMS = {  # identical definitions for every model; observed non-target genes are not used, so only target predictions differ
    'Complement_myeloid': ['C1qa', 'C1qb', 'C1qc', 'Tyrobp', 'Trem2', 'Hexb'],
    'Astroglial_lipid': ['Gfap', 'Apoe'],
    'Interferon': ['Stat2', 'Ifit3'],
    'Myelin_marker_Plp1': ['Plp1'],          # single marker: "marker-associated expression recovery"
    'Neuronal_marker_Slc17a7': ['Slc17a7'],  # single marker
}

# ------------------------------------------------------------------ data
def load(root, s, targets=T):
    p = pathlib.Path(root) / s
    def locate(names):
        for n in names:
            if (p / n).exists(): return p / n
        raise FileNotFoundError(f'{p}: {names}')
    mat = io.mmread(locate(['matrix.mtx.gz', 'matrix.mtx'])).tocsr().T
    feat = pd.read_csv(locate(['features.tsv.gz', 'features.tsv', 'genes.tsv.gz', 'genes.tsv']), sep='\t', header=None, dtype=str)
    genes = feat.iloc[:, 1].tolist()
    bc = pd.read_csv(locate(['barcodes.tsv.gz', 'barcodes.tsv']), sep='\t', header=None, dtype=str)[0]
    if bc.duplicated().any(): raise ValueError(f'{s}: duplicated barcodes')
    c = pd.read_csv(locate(['tissue_positions_list.csv', 'tissue_positions.csv', 'spatial/tissue_positions_list.csv', 'spatial/tissue_positions.csv']), header=None)
    if str(c.iloc[0, 0]).lower() == 'barcode': c = c.iloc[1:]
    c.columns = ['barcode', 'in_tissue', 'array_row', 'array_col', 'pixel_row', 'pixel_col']
    c = c.set_index('barcode').reindex(bc)
    if c.in_tissue.isna().any(): raise ValueError(f'{s}: barcodes without coordinates')
    if mat.min() < 0: raise ValueError(f'{s}: negative counts')
    if not np.allclose(mat.data, np.round(mat.data)): raise ValueError(f'{s}: non-integer counts (normalized input?)')
    ok = pd.to_numeric(c.in_tissue, errors='coerce').eq(1).to_numpy(); c = c.loc[ok]; mat = mat[ok]
    if mat.shape[1] != len(genes): raise ValueError('matrix/features mismatch')
    unique = sorted(set(genes)); ix = {g: i for i, g in enumerate(unique)}
    dup = int(len(genes) - len(unique))
    mat = mat @ sparse.csr_matrix((np.ones(len(genes)), (np.arange(len(genes)), [ix[g] for g in genes])), shape=(len(genes), len(unique)))
    missing = set(targets) - set(unique)
    if missing: raise ValueError(f'missing targets {missing}')
    ti = [ix[g] for g in targets]; non = [i for i, g in enumerate(unique) if g not in set(targets)]
    den = np.asarray(mat[:, non].sum(1)).ravel(); keep = den > 0
    c = c.iloc[np.flatnonzero(keep)]; mat = mat[keep]; den = den[keep]
    x = mat.multiply((1e4 / den)[:, None]).tocsr(); x.data = np.log1p(x.data)
    xy = c[['array_row', 'array_col']].astype(int).to_numpy(); pos = {tuple(v): i for i, v in enumerate(xy)}
    if len(pos) != len(xy): raise ValueError(f'{s}: duplicated array positions')
    def graph(offsets):
        e = [(i, pos[(r + dr, q + dc)]) for i, (r, q) in enumerate(xy) for dr, dc in offsets if (r + dr, q + dc) in pos]
        e = np.array(e, dtype=int).reshape(-1, 2)
        return sparse.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(xy),) * 2)
    a1 = graph(RING1); a2 = graph(RING2)
    if (a1 != a1.T).nnz: raise ValueError(f'{s}: asymmetric ring-1 graph')
    return dict(section=s, x=x, genes=unique, ix=ix, y=x[:, ti].toarray(), a=a1, a2=a2, xy=xy, bc=c.index.to_numpy(),
                qc=dict(spots=int(len(xy)), duplicate_symbols=dup, isolated=int((np.asarray(a1.sum(1)).ravel() == 0).sum()),
                        edges=int(a1.nnz), target_denominator_masked=True))

def gmean(a, x):
    d = np.asarray(a.sum(1)).ravel(); m = (a @ x) / np.maximum(d, 1)[:, None]
    m[d == 0] = x[d == 0]   # isolated node: neighbourhood feature = own features (documented)
    return m

def rewire(a, rng, swaps_per_edge=5):
    """Degree-preserving double-edge swap on the undirected ring-1 graph (spatial negative control)."""
    u = sparse.triu(a, 1).tocoo(); e = np.c_[u.row, u.col].copy(); E = len(e)
    S = set(map(tuple, e)); n_ok = 0
    for _ in range(swaps_per_edge * E):
        i, j = rng.integers(E, size=2)
        (p, q), (r, s) = e[i], e[j]
        if rng.random() < .5: r, s = s, r
        if len({p, q, r, s}) < 4: continue
        n1, n2 = tuple(sorted((p, s))), tuple(sorted((r, q)))
        if n1 in S or n2 in S: continue
        S -= {tuple(sorted((p, q))), tuple(sorted((r, s)))}; S |= {n1, n2}; e[i] = n1; e[j] = n2; n_ok += 1
    m = sparse.csr_matrix((np.ones(E), (e[:, 0], e[:, 1])), shape=a.shape); m = m + m.T
    assert np.array_equal(np.asarray(m.sum(1)).ravel(), np.asarray(a.sum(1)).ravel())
    return m, n_ok

def choose(ds, train, k=80, offset=0):
    """Training-only variance ranking with equal section weight (documented replacement; historical criterion unknown)."""
    shared = set.intersection(*(set(ds[s]['genes']) for s in train)) - set(T)
    g = sorted(shared); sc = []
    for s in train:
        a = ds[s]['x'][:, [ds[s]['ix'][v] for v in g]]; mu = np.asarray(a.mean(0)).ravel()
        sc.append(np.asarray(a.power(2).mean(0)).ravel() - mu ** 2)
    order = np.argsort(-np.mean(sc, 0), kind='stable')
    return [g[i] for i in order[offset:offset + k]]

def design(ds, s, genes, rng=None):
    d = ds[s]; x = d['x'][:, [d['ix'][v] for v in genes]].toarray()
    return x

# ------------------------------------------------------------------ models
def ridge(alpha=10.0): return make_pipeline(StandardScaler(), Ridge(alpha=alpha))

def fit_predict(model, Ztr, Y, Zte):
    model.fit(Ztr, Y); return np.maximum(model.predict(Zte), 0)

def inner_select(ds, train, genes, make, grid, seed):
    """Training-only hyperparameter selection by leave-one-training-section-out MAE."""
    best = None
    for hp in grid:
        errs = []
        for v in train:
            tr = [s for s in train if s != v]
            Z = np.vstack([design(ds, s, genes) for s in tr]); Y = np.vstack([ds[s]['y'] for s in tr])
            p = fit_predict(make(hp, seed), Z, Y, design(ds, v, genes)); errs.append(np.mean(np.abs(p - ds[v]['y'])))
        m = float(np.mean(errs))
        if best is None or m < best[1]: best = (hp, m)
    return best

def predictions(ds, train, test, genes, seed, extra=False, tune=False, log=None):
    """Return dict name -> (n_test x |T|) predictions. Every predictor uses only training-section targets."""
    rng = np.random.default_rng(seed); out = {}; tim = {}
    Y = np.vstack([ds[s]['y'] for s in train])
    feats = {}
    for s in train + [test]:
        x = design(ds, s, genes); a = ds[s]['a']
        feats[s] = dict(x=x, m1=gmean(a, x), r2=gmean(ds[s]['a2'], x), walk=gmean(a, gmean(a, x)),
                        perm=gmean(a, x[rng.permutation(len(x))]), rew=gmean(rewire(a, rng)[0], x))
    def fit(name, f, model=None):
        t0 = time.perf_counter(); Z = np.vstack([f(feats[s]) for s in train])
        out[name] = fit_predict(model or ridge(), Z, Y, f(feats[test])); tim[name] = time.perf_counter() - t0
    fit('Ridge', lambda F: F['x'])
    fit('Ring1', lambda F: np.hstack([F['x'], F['m1']]))
    if extra:
        g160 = choose(ds, train, 80, offset=80)  # 80 additional independent non-target genes
        for s in train + [test]: feats[s]['x2'] = design(ds, s, g160)
        fit('Ridge_160_independent', lambda F: np.hstack([F['x'], F['x2']]))
        fit('Ridge_duplicate_matched', lambda F: np.hstack([F['x'], F['x']]) / np.sqrt(2), ridge(20))
        fit('PermutedRing1_rows', lambda F: np.hstack([F['x'], F['perm']]))
        fit('RewiredRing1_degree_preserving', lambda F: np.hstack([F['x'], F['rew']]))
        fit('Ring2_walk', lambda F: np.hstack([F['x'], F['walk']]))
        fit('Ring2_strict', lambda F: np.hstack([F['x'], F['r2']]))
        fit('Ring12_multiscale', lambda F: np.hstack([F['x'], F['m1'], F['r2']]))
        # distance-weighted (ring1 weight 1, ring2 weight 1/2): one aggregated block
        fit('Ring12_distance_weighted', lambda F: np.hstack([F['x'], (6 * F['m1'] + 6 * .5 * F['r2']) / 9]))
        out['TrainingMean'] = np.broadcast_to(Y.mean(0), ds[test]['y'].shape).copy()
        # SAGE-style: fixed mean aggregator (1- and 2-hop), learned nonlinear head (MLP); target-free inputs
        fit('SAGE_mean_MLP', lambda F: np.hstack([F['x'], F['m1'], F['walk']]),
            make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=200, early_stopping=True, random_state=seed)))
        grids = {
            'ElasticNet': (lambda hp, sd: make_pipeline(StandardScaler(), MultiTaskElasticNet(alpha=hp, l1_ratio=.5, max_iter=3000, random_state=sd)), [1e-3, 1e-2, 1e-1]),
            'MLP': (lambda hp, sd: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(hp,), alpha=1e-3, max_iter=200, early_stopping=True, random_state=sd)), [32, 64, 128]),
        }
        for name, (make, grid) in grids.items():
            hp = inner_select(ds, train, genes, make, grid, seed)[0] if tune else grid[1]
            fit(name, lambda F: F['x'], make(hp, seed)); tim[name + '_hp'] = hp
        t0 = time.perf_counter(); Z = np.vstack([feats[s]['x'] for s in train])
        out['HistGB'] = np.maximum(np.column_stack([HistGradientBoostingRegressor(max_iter=100, random_state=seed).fit(Z, Y[:, j]).predict(feats[test]['x']) for j in range(len(T))]), 0)
        tim['HistGB'] = time.perf_counter() - t0
    return out, feats[test], tim

def route_features(F, a, base_unc=None):
    x, m = F['x'], F['m1']
    cols = [x.mean(1), x.std(1), (x == 0).mean(1), np.mean(np.abs(x - m), 1), np.sqrt(np.mean((x - m) ** 2, 1)), np.asarray(a.sum(1)).ravel()]
    if base_unc is not None: cols.append(base_unc)
    return np.column_stack(cols)

FEATURE_NAMES = ['mean_expr', 'sd_expr', 'sparsity', 'mad_center_neigh', 'rms_center_neigh', 'degree', 'baseline_uncertainty']

def edge_distortion(y, pb, pn, a):
    """d_it: increase in edge-difference error of the corrected prediction over the baseline, averaged over the spot's edges."""
    r, c = a.nonzero()
    eb = np.abs((pb[r] - pb[c]) - (y[r] - y[c])); en = np.abs((pn[r] - pn[c]) - (y[r] - y[c]))
    out = np.zeros_like(y); cnt = np.zeros(y.shape[0])
    np.add.at(out, r, en - eb); np.add.at(cnt, r, 1)
    return out / np.maximum(cnt, 1)[:, None]

def select(score, budget, cap=False):
    """Exact-coverage selection of ceil(B*n) units by descending score with stable tie-breaking.
    cap=True: 'at most B' -- units with non-positive predicted utility are never corrected."""
    n = score.size; k = int(np.ceil(budget * n - 1e-12)); order = np.argsort(-score.ravel(), kind='stable')
    mask = np.zeros(n, bool); mask[order[:k]] = True
    if cap: mask &= score.ravel() > 0
    return mask.reshape(score.shape)

# ------------------------------------------------------------------ metrics
def spatial(y, p, a):
    r, c = a.nonzero(); n = len(y)
    def moran(v):
        z = v - v.mean(); den = np.sum(z * z)
        return n / len(r) * np.sum(z[r] * z[c]) / den if len(r) and den > 0 else np.nan
    ey = np.mean(np.abs(y[r] - y[c])); ep = np.mean(np.abs(p[r] - p[c]))
    return dict(Moran_obs=moran(y), Moran_pred=moran(p), Moran_error=abs(moran(y) - moran(p)), Edge_amp_obs=ey, Edge_amp_pred=ep,
                Edge_amp_ratio=ep / ey if ey > 0 else np.nan, Edge_amp_error=abs(ep - ey), Edge_diff_MAE=np.mean(np.abs((p[r] - p[c]) - (y[r] - y[c]))))

def safe_corr(f, a, b):
    if np.std(a) == 0 or np.std(b) == 0: return np.nan
    return float(f(a, b)[0])

# ------------------------------------------------------------------ experiment
def run(ds, folds, out, seed, extra=False, tune=False, etas=(0.0, 0.5, 1.0)):
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    rows, prog, routes, tim, feats_used, harm = [], [], [], [], [], []
    pred_path = out / 'predictions.csv.gz'; pred_path.unlink(missing_ok=True)
    for train, test, role in folds:
        genes = choose(ds, train)                      # ONE feature set per outer fold, reused by inner folds (fixes v1 shift)
        assert len(genes) == 80 and not set(genes) & set(T)
        feats_used += [(role, test, g) for g in genes]
        # ---- nested utility labels from held-out training sections, same 80 genes
        U, Ug, Dg, Fz = [], [], [], []
        for v in train:
            inner = [s for s in train if s != v]
            p, F, _ = predictions(ds, inner, v, genes, seed)
            unc = np.std([predictions(ds, [s], v, genes, seed)[0]['Ridge'] for s in inner], axis=0).mean(1)
            y = ds[v]['y']; u = np.abs(y - p['Ridge']) - np.abs(y - p['Ring1'])
            U.append(u.mean(1)); Ug.append(u); Dg.append(edge_distortion(y, p['Ridge'], p['Ring1'], ds[v]['a']))
            Fz.append(route_features(F, ds[v]['a'], unc))
        Fz = np.vstack(Fz); U = np.concatenate(U); Ug = np.vstack(Ug); Dg = np.vstack(Dg)
        t0 = time.perf_counter(); tracemalloc.start()
        p, F, tm = predictions(ds, train, test, genes, seed, extra, tune)
        unc = np.std([predictions(ds, [s], test, genes, seed)[0]['Ridge'] for s in train], axis=0).mean(1)
        f = route_features(F, ds[test]['a'], unc)
        y = ds[test]['y']; a = ds[test]['a']; b = p['Ridge']; nb = p['Ring1']; n, G = y.shape
        scores = {}
        sc = StandardScaler().fit(Fz)
        def util_model(cols, target): return Ridge(alpha=10).fit(sc.transform(Fz)[:, cols], target)
        allc = list(range(Fz.shape[1]))
        scores['UtilityGate'] = util_model(allc, U).predict(sc.transform(f))
        for eta in etas[1:]:
            scores[f'StructureUtilityGate_eta{eta}'] = util_model(allc, U - eta * Dg.mean(1)).predict(sc.transform(f))
        for j, name in enumerate(FEATURE_NAMES):   # feature ablation: drop one feature
            keep = [c for c in allc if c != j]
            scores[f'UtilityGate_drop_{name}'] = util_model(keep, U).predict(sc.transform(f)[:, keep])
        scores['RandomGate'] = None
        scores['LowHeterogeneityGate'] = -f[:, 3]
        scores['CorrectionMagnitudeGate'] = np.mean(np.abs(nb - b), 1)
        scores['UncertaintyGate'] = f[:, 6]
        # gene-specific utility (joint gene-spot selection, budget in gene-spot pairs = B * n * |T|)
        Zs = sc.transform(Fz); gs = np.column_stack([Ridge(alpha=10).fit(Zs, Ug[:, j]).predict(sc.transform(f)) for j in range(G)])
        route_time = time.perf_counter() - t0
        for name, s in scores.items():
            reps = range(20) if name == 'RandomGate' else [0]
            for B in BUDGETS:
                for cap in ([False, True] if name.startswith(('UtilityGate', 'StructureUtility')) and B < 1 else [False]):
                    for rep in reps:
                        ss = np.random.default_rng(seed * 1000 + rep).random(n) if name == 'RandomGate' else s
                        mask = select(ss, B, cap)
                        key = f'{name}{"_cap" if cap else ""}_B{int(B*100)}' + (f'_r{rep}' if name == 'RandomGate' else '')
                        p[key] = np.where(mask[:, None], nb, b)
                        if rep == 0: routes += [(role, test, seed, key, str(bc), float(v), int(m)) for bc, v, m in zip(ds[test]['bc'], ss, mask)]
                        ug = np.abs(y - b) - np.abs(y - nb)
                        harm.append((role, test, seed, key, B, int(mask.sum()), mask.mean(), float((ug.mean(1)[mask] < 0).mean()) if mask.any() else np.nan,
                                     float((ug.mean(1)[mask] > 0).sum() / max((ug.mean(1) > 0).sum(), 1))))
        for B in BUDGETS:
            m = select(gs, B); key = f'GeneSpecificUtilityGate_B{int(B*100)}'; p[key] = np.where(m, nb, b)
            ug = np.abs(y - b) - np.abs(y - nb)
            harm.append((role, test, seed, key, B, int(m.sum()), m.mean(), float((ug[m] < 0).mean()) if m.any() else np.nan, float((ug[m] > 0).sum() / max((ug > 0).sum(), 1))))
        cur, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
        tim += [(role, test, seed, k, v) for k, v in tm.items()] + [(role, test, seed, 'routing_all', route_time), (role, test, seed, 'peak_python_MB', peak / 2**20)]
        for name, v in p.items():
            for j, gene in enumerate(T):
                e = v[:, j] - y[:, j]
                rows.append(dict(role=role, section=test, seed=seed, model=name, gene=gene, n=n, MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e * e)),
                                 SSE=float(np.sum(e * e)), SAE=float(np.sum(np.abs(e))),
                                 Pearson=safe_corr(pearsonr, y[:, j], v[:, j]), Spearman=safe_corr(spearmanr, y[:, j], v[:, j]), **spatial(y[:, j], v[:, j], a)))
            for pn, gg in PROGRAMS.items():
                jj = [T.index(g) for g in gg]; mu = np.vstack([ds[s]['y'] for s in train])[:, jj]
                z = lambda M: ((M - mu.mean(0)) / np.where(mu.std(0) > 0, mu.std(0), 1)).mean(1)   # training-standardized score
                o, q = z(y[:, jj]), z(v[:, jj]); st = spatial(o, q, a)
                prog.append(dict(role=role, section=test, seed=seed, model=name, program=pn, n_genes=len(gg), MAE=np.mean(np.abs(o - q)), RMSE=np.sqrt(np.mean((o - q) ** 2)),
                                 Pearson=safe_corr(pearsonr, o, q), Spearman=safe_corr(spearmanr, o, q), Moran_error=st['Moran_error'], Edge_diff_MAE=st['Edge_diff_MAE']))
            pd.DataFrame({'role': role, 'section': test, 'seed': seed, 'model': name, 'barcode': np.repeat(ds[test]['bc'], G), 'gene': np.tile(T, n),
                          'observed': y.ravel(), 'predicted': v.ravel()}).to_csv(pred_path, index=False, mode='a', header=not pred_path.exists(), compression='gzip')
        print('finished', role, test, flush=True)
    df = pd.DataFrame(rows); df.to_csv(out / 'per_gene.csv', index=False)
    mac = df.groupby(['role', 'seed', 'model'])[['MAE', 'RMSE', 'Pearson', 'Spearman', 'Moran_error', 'Edge_amp_error', 'Edge_diff_MAE']].mean().add_prefix('macro_')
    pooled = df.groupby(['role', 'seed', 'model']).apply(lambda g: pd.Series({'pooled_MAE': g.SAE.sum() / (g.n.sum()), 'pooled_RMSE': np.sqrt(g.SSE.sum() / g.n.sum())}), include_groups=False)
    mac.join(pooled).reset_index().to_csv(out / 'aggregate.csv', index=False)
    pd.DataFrame(prog).to_csv(out / 'program_recovery.csv', index=False)
    pd.DataFrame(routes, columns='role section seed model barcode score selected'.split()).to_csv(out / 'routing.csv.gz', index=False)
    pd.DataFrame(harm, columns='role section seed model budget corrected_units realized_coverage harmful_fraction beneficial_recovery'.split()).to_csv(out / 'routing_quality.csv', index=False)
    pd.DataFrame(tim, columns='role section seed item value'.split()).to_csv(out / 'timing_memory.csv', index=False)
    pd.DataFrame(feats_used, columns=['role', 'section', 'gene']).to_csv(out / 'features.csv', index=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=pathlib.Path, required=True); ap.add_argument('--out', type=pathlib.Path, required=True)
    ap.add_argument('--seed', type=int, default=2026); ap.add_argument('--extra', action='store_true'); ap.add_argument('--tune', action='store_true')
    ap.add_argument('--external', nargs='*', default=[]); ap.add_argument('--historical-exploratory', action='store_true')
    ap.add_argument('--label', default='REAL_DATA')
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()): raise SystemExit(f'{a.out} exists and is not empty; runs are never overwritten')
    secs = DEV + ([OLD] if a.historical_exploratory else []) + a.external
    ds = {s: load(a.data, s) for s in secs}
    folds = [([v for v in DEV if v != s], s, 'development') for s in DEV] + [(DEV, s, 'external_candidate') for s in a.external] + \
            ([(DEV, OLD, 'historical_exploratory')] if a.historical_exploratory else [])
    run(ds, folds, a.out, a.seed, a.extra, a.tune)
    (a.out / 'run.json').write_text(json.dumps(dict(implementation='ImmuAssim-ST reference v2 (not historical)', label=a.label, seed=a.seed,
        python=sys.version, platform=platform.platform(), qc={s: ds[s]['qc'] for s in secs}, budgets=BUDGETS, ridge_alpha=10, predictors=80,
        args={k: str(v) for k, v in vars(a).items()}), indent=2))

if __name__ == '__main__':
    main()
