"""Spatial expression and neighborhood utility analyses.

1. Utility ranking validation: re-derives the frozen utility scores of the strict-nested
   protocol for every evaluation section, the paired base predictions, and the realized utility
   u_it = |y - yhatB| - |y - yhatN|. Scores are never fitted to evaluation outcomes.
2. Observed-expression descriptors: abundance, detection fraction, row-standardized
   Moran's I, program scores, TF-transcript associations, candidate ligand-receptor co-detection.

Usage: PYTHONPATH=scripts python scripts/utility_and_biology_analysis.py --data DATA --out OUT --seed 2026
"""
import argparse, json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '1')
sys.path[:0] = [str(ROOT / 'src' / p) for p in ('strict_nested_v3', 'reference_implementation')]
import numpy as np, pandas as pd
from scipy import io, sparse
from scipy.stats import spearmanr, rankdata
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import immuassim_v2 as m
import strict_nested_v3 as sn

T = m.T
SECTION_LABEL = {'GSM7437221': 'Control', 'GSM7437222': 'D1', 'GSM7437223': 'D3', 'GSM7437224': 'D7',
                 'GSM7437225': 'D7*', 'EXT_WT': 'WT', 'EXT_KO': 'KO'}
# Single explicit program definition used for observed scores and reconstruction recovery.
PROGRAMS = {'Complement': ['C1qa', 'C1qb', 'C1qc'], 'Myeloid': ['Spi1', 'Tyrobp', 'Trem2', 'Hexb', 'P2ry12'],
            'Interferon': ['Stat2', 'Ifit3'], 'Astroglial_lipid': ['Gfap', 'Apoe']}
# Candidate ligand-receptor pairs (spot-level co-detection only; not directional signalling).
LR = [('Apoe', 'Trem2'), ('Apoe', 'Lrp1'), ('Apoe', 'Ldlr'), ('Spp1', 'Cd44'), ('Csf1', 'Csf1r'),
      ('Cx3cl1', 'Cx3cr1'), ('Tgfb1', 'Tgfbr1'), ('Ccl3', 'Ccr5'), ('Ccl12', 'Ccr2'), ('C3', 'Itgam')]


def learn(z, zz, target):
    return make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(z, target).predict(zz)


def frozen_scores(ds, tr, te, seed):
    """Same computations as strict_nested_v3.gate (extra=False), with scores returned."""
    U, Q, D = [], [], []
    for v in tr:
        inner = [s for s in tr if s != v]
        p, f, g = sn.build(ds, inner, v, seed); y = ds[v]['y']; b, n = p['Ridge80'], p['Ring1']
        U.append(abs(y - b) - abs(y - n)); D.append(m.edge_distortion(y, b, n, ds[v]['a'])); Q.append(f)
    q, u, d = np.vstack(Q), np.vstack(U), np.vstack(D)
    p, f, g = sn.build(ds, tr, te, seed); b, n = p['Ridge80'], p['Ring1']
    sc = {'GeneUtility': learn(q, f, u), 'StructureGeneUtility': learn(q, f, u - .5 * d),
          'SharedUtility': np.repeat(learn(q, f, u.mean(1))[:, None], len(T), 1),
          'CorrectionMagnitude': np.repeat(np.mean(abs(n - b), 1)[:, None], len(T), 1),
          'EntryMagnitude': np.abs(n - b)}
    return b, n, sc, f


def topk(score, k):
    o = np.argsort(-score.ravel(), kind='stable'); msk = np.zeros(score.size, bool); msk[o[:k]] = True
    return msk.reshape(score.shape)


def ranking_rows(sec, y, b, n, sc, seed):
    u = np.abs(y - b) - np.abs(y - n); pos = u > 0
    rows, grows = [], []
    ns = int(np.ceil(.5 * len(y) - 1e-12)); K = ns * len(T)
    oracle = topk(u, K); orc = u[oracle].sum()
    rng = np.random.default_rng(seed)
    rnd = [u[topk(rng.random(u.shape), K)].sum() for _ in range(20)]
    for name, s in list(sc.items()) + [('Oracle_retrospective', u)]:
        msk = (np.broadcast_to(topk(s[:, 0], ns)[:, None], u.shape) if name in ('SharedUtility', 'CorrectionMagnitude') else topk(s, K))
        assert msk.sum() == K
        flat_s, flat_u = s.ravel(), u.ravel()
        rows.append(dict(section=sec, method=name, n_entries=u.size, positive_prevalence=pos.mean(), zero_utility_fraction=(u == 0).mean(),
                         spearman_pooled=spearmanr(flat_s, flat_u).correlation if np.ptp(flat_s) > 0 else np.nan,
                         AUROC_pooled=roc_auc_score(pos.ravel(), flat_s) if 0 < pos.mean() < 1 else np.nan,
                         AUPRC_pooled=average_precision_score(pos.ravel(), flat_s) if pos.any() else np.nan,
                         K=K, precision_at_K=pos[msk].mean(), cum_utility_selected=u[msk].sum(),
                         cum_utility_random_mean=float(np.mean(rnd)), cum_utility_oracle=orc,
                         fraction_of_oracle=u[msk].sum() / orc if orc > 0 else np.nan, MAE_at_B50=np.abs(np.where(msk, n, b) - y).mean()))
        for j, g in enumerate(T):
            sj, uj, pj = s[:, j], u[:, j], pos[:, j]
            grows.append(dict(section=sec, method=name, gene=g, positive_prevalence=pj.mean(),
                              spearman=spearmanr(sj, uj).correlation if np.ptp(sj) > 0 and np.ptp(uj) > 0 else np.nan,
                              AUROC=roc_auc_score(pj, sj) if 0 < pj.mean() < 1 and np.ptp(sj) > 0 else np.nan,
                              AUPRC=average_precision_score(pj, sj) if pj.any() and np.ptp(sj) > 0 else np.nan,
                              selected_fraction=msk[:, j].mean(), precision_selected=pj[msk[:, j]].mean() if msk[:, j].any() else np.nan,
                              cum_utility_selected=uj[msk[:, j]].sum()))
    return rows, grows, u


def moran_rs(v, a):
    """Row-standardized Moran's I (Eq. 13)."""
    deg = np.asarray(a.sum(1)).ravel(); r, c = a.nonzero(); w = 1 / deg[r]
    z = v - v.mean(); den = np.sum(z * z)
    return len(v) / w.sum() * np.sum(w * z[r] * z[c]) / den if den > 0 else np.nan


def raw_counts(root, s, genes):
    """Raw in-tissue counts for extra genes (candidate L-R analysis)."""
    p = Path(root) / s
    mat = io.mmread(p / 'matrix.mtx.gz').tocsr().T
    feat = pd.read_csv(p / 'features.tsv.gz', sep='\t', header=None, dtype=str)[1].tolist()
    bc = pd.read_csv(p / 'barcodes.tsv.gz', sep='\t', header=None, dtype=str)[0]
    out = {}
    for g in genes:
        idx = [i for i, x in enumerate(feat) if x == g]
        out[g] = np.asarray(mat[:, idx].sum(1)).ravel() if idx else None
    return bc, out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=2026); a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    secs = m.DEV + [m.OLD, 'EXT_WT', 'EXT_KO']; ds = {s: m.load(a.data, s) for s in secs}
    evals = [([x for x in m.DEV if x != s], s) for s in m.DEV] + [(m.DEV, m.OLD), (m.DEV, 'EXT_WT'), (m.DEV, 'EXT_KO')]
    R, G, S = [], [], []
    for tr, te in evals:
        b, n, sc, f = frozen_scores(ds, tr, te, a.seed); y = ds[te]['y']
        r, g, u = ranking_rows(SECTION_LABEL[te], y, b, n, sc, a.seed); R += r; G += g
        pd.DataFrame(dict(section=SECTION_LABEL[te], barcode=np.repeat(ds[te]['bc'], len(T)), gene=np.tile(T, len(y)), observed=y.ravel(),
                          pred_Ridge80=b.ravel(), pred_Ring1=n.ravel(), realized_utility=u.ravel(),
                          **{f'score_{k}': v.ravel() for k, v in sc.items()})).to_csv(a.out / f'utility_scores_{SECTION_LABEL[te].replace(chr(42), "star")}.csv.gz', index=False, compression='gzip', float_format='%.6g')
        print('scores', te, flush=True)
    pd.DataFrame(R).to_csv(a.out / 'Utility_Ranking_Section.csv', index=False); pd.DataFrame(G).to_csv(a.out / 'Utility_Ranking_Gene.csv', index=False)

    # Observed descriptors
    dev_y = np.vstack([ds[s]['y'] for s in m.DEV]); mu, sd = dev_y.mean(0), dev_y.std(0); sd[sd == 0] = 1
    E, P, A, L, M = [], [], [], [], []
    extra = sorted({g for p in LR for g in p} - set(T))
    for s in secs:
        y, aa, lab = ds[s]['y'], ds[s]['a'], SECTION_LABEL[s]
        for j, g in enumerate(T):
            E.append(dict(section=lab, gene=g, n_spots=len(y), mean_log_norm=y[:, j].mean(), detection_fraction=(y[:, j] > 0).mean(), moran_I_rowstd=moran_rs(y[:, j], aa)))
        z = (y - mu) / sd
        for pn, gg in PROGRAMS.items():
            sc = z[:, [T.index(g) for g in gg]].mean(1)
            P.append(dict(section=lab, program=pn, mean_score=sc.mean(), moran_I_rowstd=moran_rs(sc, aa)))
            M.append(pd.DataFrame(dict(section=lab, program=pn, barcode=ds[s]['bc'], array_row=ds[s]['xy'][:, 0], array_col=ds[s]['xy'][:, 1], score=sc)))
        for tf in ('Spi1', 'Stat2'):
            for g in T:
                if g in ('Spi1', 'Stat2'): continue
                A.append(dict(section=lab, tf_transcript=tf, target=g, spearman=spearmanr(y[:, T.index(tf)], y[:, T.index(g)]).correlation))
        bc, cnt = raw_counts(a.data, s, extra)
        keep = pd.Index(bc).get_indexer(ds[s]['bc']); assert (keep >= 0).all()
        for lg, rc in LR:
            vl = y[:, T.index(lg)] if lg in T else (cnt[lg][keep] if cnt.get(lg) is not None else None)
            vr = y[:, T.index(rc)] if rc in T else (cnt[rc][keep] if cnt.get(rc) is not None else None)
            if vl is None or vr is None:
                L.append(dict(section=lab, ligand=lg, receptor=rc, available=False)); continue
            L.append(dict(section=lab, ligand=lg, receptor=rc, available=True, n_spots=len(vl), ligand_detection=(vl > 0).mean(), receptor_detection=(vr > 0).mean(),
                          co_detection=((vl > 0) & (vr > 0)).mean(), expected_if_independent=(vl > 0).mean() * (vr > 0).mean(), spearman=spearmanr(vl, vr).correlation))
    pd.DataFrame(E).to_csv(a.out / 'Observed_Target_Descriptors.csv', index=False); pd.DataFrame(P).to_csv(a.out / 'Observed_Program_Scores.csv', index=False)
    pd.DataFrame(A).to_csv(a.out / 'TF_Transcript_Associations.csv', index=False); pd.DataFrame(L).to_csv(a.out / 'Candidate_LR_Codetection.csv', index=False)
    pd.concat(M).to_csv(a.out / 'Observed_Program_Maps.csv.gz', index=False, compression='gzip', float_format='%.5g')
    xy = pd.concat([pd.DataFrame(dict(section=SECTION_LABEL[s], barcode=ds[s]['bc'], array_row=ds[s]['xy'][:, 0], array_col=ds[s]['xy'][:, 1])) for s in secs])
    xy.to_csv(a.out / 'Spot_Coordinates.csv.gz', index=False, compression='gzip')
    (a.out / 'program_definition.json').write_text(json.dumps(dict(programs=PROGRAMS, reference='mean and population SD of the four development sections', LR_pairs=LR), indent=1))
    print('done', flush=True)


if __name__ == '__main__':
    main()
