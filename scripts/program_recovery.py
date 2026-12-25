"""Expression-program score recovery with the single program definition of utility_and_biology_analysis.py.
Scores use the mean and population SD of the outer training sections (development folds) or of the four
development sections (D7*, WT, KO). Usage: python scripts/program_recovery.py --run RUN --out OUT
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from evaluate_run import blocks, T, LAB
PROGRAMS = {'Complement': ['C1qa', 'C1qb', 'C1qc'], 'Myeloid': ['Spi1', 'Tyrobp', 'Trem2', 'Hexb', 'P2ry12'],
            'Interferon': ['Stat2', 'Ifit3'], 'Astroglial_lipid': ['Gfap', 'Apoe']}
MODELS = {'Ridge80', 'Ridge160', 'Ring1', 'GeneUtility_B50', 'StructureGeneUtility_B50', 'SharedUtility_B50', 'CorrectionMagnitude_B50'}
DEV = ['Control', 'D1', 'D3', 'D7']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run', type=Path, required=True); ap.add_argument('--out', type=Path, required=True); a = ap.parse_args()
    obs, pred = {}, {}
    for path in (a.run / 'GSE233814_strict_nested' / 'predictions.csv.gz', a.run / 'external_predictions.csv.gz'):
        for (sec, model), d in blocks(path, ['section', 'model', 'barcode', 'gene', 'observed', 'predicted']):
            if model not in MODELS: continue
            lab = LAB[sec]; o = d.pivot(index='barcode', columns='gene', values='observed')[T]; p = d.pivot(index='barcode', columns='gene', values='predicted').loc[o.index, T]
            obs[lab] = o; pred[(lab, model)] = p
    rows = []
    for (lab, model), p in pred.items():
        tr = [s for s in DEV if s != lab] if lab in DEV else DEV
        ref = pd.concat([obs[s] for s in tr]); mu, sd = ref.mean(), ref.std(ddof=0).replace(0, 1)
        for pn, gg in PROGRAMS.items():
            so = ((obs[lab][gg] - mu[gg]) / sd[gg]).mean(1); sp = ((p[gg] - mu[gg]) / sd[gg]).mean(1)
            rows.append(dict(section=lab, model=model, program=pn, spearman=spearmanr(so, sp).correlation, MAE=float(np.abs(so - sp).mean())))
    pd.DataFrame(rows).to_csv(a.out / 'Program_Recovery.csv', index=False); print(pd.DataFrame(rows).groupby(['program', 'model']).spearman.mean().unstack().round(3))


if __name__ == '__main__':
    main()
