"""Uniform evaluation of a fresh strict-nested run (2026-12-07 revision).

Streams predictions.csv.gz (primary study) and external_predictions.csv.gz (GSE295060), and
computes for every section x model x gene: MAE, RMSE, row-standardized Moran's I error (Eq. 13),
edge-amplitude retention and edge-difference MAE; and for every section x model the Spearman
correlation of all 91 target pairs (observed and predicted on the same spots).
Usage: PYTHONPATH=scripts python scripts/evaluate_run.py --run RUN --coords Spot_Coordinates.csv.gz --out OUT
"""
import argparse, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from spatial_metrics import graph, metrics

T = 'C1qa C1qb C1qc Tyrobp Spi1 P2ry12 Hexb Trem2 Apoe Stat2 Ifit3 Gfap Plp1 Slc17a7'.split()
LAB = {'GSM7437221': 'Control', 'GSM7437222': 'D1', 'GSM7437223': 'D3', 'GSM7437224': 'D7', 'GSM7437225': 'D7*', 'EXT_WT': 'WT', 'EXT_KO': 'KO'}
PAIRS = list(itertools.combinations(range(len(T)), 2))


def blocks(path, cols):
    key, buf = None, []
    for ch in pd.read_csv(path, usecols=cols, chunksize=2_000_000):
        for k, g in ch.groupby(['section', 'model'], sort=False):
            if key is not None and k != key:
                yield key, pd.concat(buf); buf = []
            key = k; buf.append(g)
    if buf: yield key, pd.concat(buf)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run', type=Path, required=True); ap.add_argument('--coords', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    xy = pd.read_csv(a.coords); G = {}
    for s, g in xy.groupby('section'):
        G[s] = (g.barcode.to_numpy(), graph(g[['array_row', 'array_col']].to_numpy()))
    rows, corr, seen = [], [], set()
    srcs = [(a.run / 'GSE233814_strict_nested' / 'predictions.csv.gz', ['section', 'model', 'barcode', 'gene', 'observed', 'predicted']),
            (a.run / 'external_predictions.csv.gz', ['section', 'model', 'barcode', 'gene', 'observed', 'predicted'])]
    for path, cols in srcs:
        for (sec, model), d in blocks(path, cols):
            lab = LAB[sec]; assert (lab, model) not in seen, (lab, model); seen.add((lab, model))
            bc, (r, c, deg) = G[lab]
            Y = d.pivot(index='barcode', columns='gene', values='observed').loc[bc, T].to_numpy()
            P = d.pivot(index='barcode', columns='gene', values='predicted').loc[bc, T].to_numpy()
            for j, g in enumerate(T):
                rows.append(dict(section=lab, model=model, gene=g, **metrics(Y[:, j], P[:, j], r, c, deg)))
            ro = spearmanr(Y).correlation; rp = spearmanr(P).correlation
            for i, j in PAIRS:
                corr.append(dict(section=lab, model=model, gene_a=T[i], gene_b=T[j], rho_obs=ro[i, j], rho_pred=rp[i, j]))
    pd.DataFrame(rows).to_csv(a.out / 'Gene_Metrics_All_Models.csv.gz', index=False, compression='gzip')
    pd.DataFrame(corr).to_csv(a.out / 'Pair_Correlations_All_Models.csv.gz', index=False, compression='gzip')
    print('sections x models', len(seen))


if __name__ == '__main__':
    main()
