"""Automated software tests for immuassim_v2 on SYNTHETIC inputs only. No scientific result is produced or retained."""
import tempfile, pathlib, numpy as np, pandas as pd, json
from scipy import io, sparse
import immuassim_v2 as M

def write_section(root, s, rng, n_side=9, extra_genes=200, corrupt=None):
    genes = M.T + [f'Gene{i}' for i in range(extra_genes)]
    rows = [(r, 2 * c + (r % 2)) for r in range(n_side) for c in range(n_side)]
    n = len(rows); field = np.array([np.sin(r / 3) + np.cos(c / 5) for r, c in rows])
    lam = np.exp(0.5 * field[None, :] + rng.normal(0, .3, (len(genes), n))) * 2
    counts = rng.poisson(lam)
    if corrupt == 'negative': counts = counts.astype(float); counts[0, 0] = -1
    if corrupt == 'float': counts = counts.astype(float) + 0.5
    p = root / s; p.mkdir(parents=True)
    io.mmwrite(p / 'matrix.mtx', sparse.coo_matrix(counts))
    pd.DataFrame({'id': range(len(genes)), 'symbol': genes}).to_csv(p / 'features.tsv', sep='\t', header=False, index=False)
    bc = [f'{s}_BC{i}' for i in range(n)]
    if corrupt == 'dupbc': bc[1] = bc[0]
    pd.Series(bc).to_csv(p / 'barcodes.tsv', header=False, index=False)
    pd.DataFrame([[b, 1, r, c, 0, 0] for b, (r, c) in zip(bc, rows)]).to_csv(p / 'tissue_positions_list.csv', header=False, index=False)
    return counts, genes

def main():
    rng = np.random.default_rng(7); res = {}
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        for s in M.DEV: write_section(root, s, rng)
        ds = {s: M.load(root, s) for s in M.DEV}
        # 1 target masking: no target among predictors; denominator excludes targets
        g = M.choose(ds, M.DEV[:3]); assert len(g) == 80 and not set(g) & set(M.T); res['no_target_in_predictors'] = True
        s = M.DEV[0]; p = root / s; m = io.mmread(p / 'matrix.mtx').tocsr(); m = m.tolil()
        m[M.T.index(M.T[0]) if False else 0, :] = m[0, :].toarray() * 50  # inflate target counts (row 0 = C1qa)
        io.mmwrite(p / 'matrix.mtx', m.tocoo()); d2 = M.load(root, s)
        nz = [d2['ix'][v] for v in g]
        assert np.allclose(d2['x'][:, nz].toarray(), ds[s]['x'][:, nz].toarray()); res['predictors_invariant_to_target_counts'] = True
        # 2 graph validity and degree-preserving rewiring
        a = ds[s]['a']; assert (a != a.T).nnz == 0 and a.diagonal().sum() == 0
        r, k = M.rewire(a, np.random.default_rng(1)); assert np.array_equal(np.asarray(r.sum(1)).ravel(), np.asarray(a.sum(1)).ravel()) and k > 0
        res['graph_symmetric_no_self_loops'] = res['rewire_preserves_degree'] = True
        assert ds[s]['a2'].nnz > 0 and (ds[s]['a2'].multiply(a)).nnz == 0; res['ring2_disjoint_from_ring1'] = True
        # 3 budget selection
        sc = np.random.default_rng(3).normal(size=101)
        for B in M.BUDGETS:
            assert M.select(sc, B).sum() == int(np.ceil(B * 101 - 1e-12)); assert M.select(sc, B, cap=True).sum() <= int(np.ceil(B * 101 - 1e-12))
            assert not (M.select(sc, B, cap=True) & (sc <= 0)).any()
        res['budget_exact_and_cap'] = True
        # 4 input validation
        for bad in ['negative', 'float', 'dupbc']:
            bd = root / f'bad_{bad}'; write_section(bd, 'X', rng, corrupt=bad)
            try: M.load(bd, 'X'); raise AssertionError(bad)
            except ValueError: pass
        res['rejects_negative_float_duplicate_barcode'] = True
        # 5 end-to-end synthetic run with all models, nested routing, tuning
        out = root / 'run'; M.run(ds, [([v for v in M.DEV if v != t], t, 'SYNTHETIC_TEST_ONLY') for t in M.DEV[:2]], out, 2026, extra=True, tune=True)
        pg = pd.read_csv(out / 'per_gene.csv'); ag = pd.read_csv(out / 'aggregate.csv')
        assert np.isfinite(pg.MAE).all() and (pg.groupby(['section', 'model']).size() == 14).all()
        chk = pg.groupby(['role', 'seed', 'model']).MAE.mean().reset_index().merge(ag, on=['role', 'seed', 'model'])
        assert np.allclose(chk.MAE, chk.macro_MAE); res['aggregate_matches_per_gene'] = True
        pr = pd.read_csv(out / 'predictions.csv.gz'); assert (pr.predicted >= 0).all() and pr.groupby(['section', 'model']).size().nunique() == 1
        res['predictions_nonnegative_aligned'] = True
        rq = pd.read_csv(out / 'routing_quality.csv'); ex = rq[~rq.model.str.contains('_cap_')]
        assert (ex.realized_coverage.round(6) >= ex.budget - 1e-9).all(); res['realized_coverage_recorded'] = True
        res['models_evaluated'] = int(pg.model.nunique())
        f = pd.read_csv(out / 'features.csv'); assert not set(f.gene) & set(M.T)
    print(json.dumps(res, indent=1)); print('PASS: all software tests on synthetic inputs. No scientific results retained.')

if __name__ == '__main__':
    main()
