"""Summary tables for the manuscript from a fresh run (evaluate_run.py + utility_and_biology_analysis.py outputs).
Usage: python scripts/summarize_results.py --eval EVAL --addon ADDON --run RUN --out OUT
"""
import argparse, itertools, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr

T = 'C1qa C1qb C1qc Tyrobp Spi1 P2ry12 Hexb Trem2 Apoe Stat2 Ifit3 Gfap Plp1 Slc17a7'.split()
DEV = ['Control', 'D1', 'D3', 'D7']; ALL = DEV + ['D7*', 'WT', 'KO']
GROUP = {**{s: 'Development' for s in DEV}, 'D7*': 'D7*', 'WT': 'WT', 'KO': 'KO'}
CAT = {'C1qa': 'Complement', 'C1qb': 'Complement', 'C1qc': 'Complement', 'Spi1': 'Myeloid', 'Tyrobp': 'Myeloid', 'Trem2': 'Myeloid', 'Hexb': 'Myeloid', 'P2ry12': 'Myeloid',
       'Stat2': 'Interferon', 'Ifit3': 'Interferon', 'Gfap': 'Astroglial-lipid', 'Apoe': 'Astroglial-lipid', 'Plp1': 'Myelin', 'Slc17a7': 'Neuronal'}
MET = ['MAE', 'RMSE', 'Moran_abs_error', 'edge_retention', 'edge_diff_MAE']


def signflip(d):
    """Exact two-sided sign-flip test of mean(d) = 0 over all 2^k sign assignments."""
    d = np.asarray(d, float); k = len(d)
    signs = np.array(list(itertools.product([1, -1], repeat=k)))
    null = np.abs((signs * d).mean(1)); return float(np.mean(null >= abs(d.mean()) - 1e-15))


def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(x, type=Path, required=True) for x in ('--eval', '--addon', '--run', '--out')]
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); S = {}
    g = pd.read_csv(a.eval / 'Gene_Metrics_All_Models.csv.gz'); g['group'] = g.section.map(GROUP)
    # section-level means (equal gene weight), then development = equal-section mean
    sec = g.groupby(['section', 'group', 'model'])[MET].mean().reset_index(); sec.to_csv(a.out / 'Section_Metrics_All_Models.csv', index=False)
    grp = sec.groupby(['group', 'model'])[MET].mean().reset_index(); grp.to_csv(a.out / 'Group_Metrics_All_Models.csv', index=False)
    # random allocation: summarise 20 draws per budget
    rnd = grp[grp.model.str.startswith('RandomGene_')].copy(); rnd['budget'] = rnd.model.str.extract(r'_B(\d+)_')[0].astype(int)
    rnd.groupby(['group', 'budget'])[MET].agg(['mean', 'min', 'max']).to_csv(a.out / 'Random_Allocation_Summary.csv')
    # coverage curves for allocation policies
    pol = grp[grp.model.str.match(r'^(GeneUtility|StructureGeneUtility|SharedUtility|CorrectionMagnitude|LowHeterogeneity)_B\d+$')].copy()
    pol['policy'] = pol.model.str.replace(r'_B\d+$', '', regex=True); pol['budget'] = pol.model.str.extract(r'_B(\d+)$')[0].astype(int)
    r2 = rnd.groupby(['group', 'budget'])[MET].mean().reset_index(); r2['policy'] = 'Random (mean of 20)'
    cov = pd.concat([pol, r2]); cov.to_csv(a.out / 'Coverage_Curves.csv', index=False)
    # neighbourhood benefit per gene x section (Ridge80 MAE - Ring1 MAE)
    w = g[g.model.isin(['Ridge80', 'Ring1', 'GeneUtility_B50'])].pivot_table(index=['section', 'gene'], columns='model', values='MAE').reset_index()
    w['benefit'] = w.Ridge80 - w.Ring1; w['GU_minus_Ring1'] = w.GeneUtility_B50 - w.Ring1
    w.to_csv(a.out / 'Neighbourhood_Benefit.csv', index=False)
    dv = w[w.section.isin(DEV)]; S['dev_gene_section_improved'] = int((dv.benefit > 0).sum()); S['dev_gene_section_total'] = len(dv)
    S['d7star_genes_improved'] = int((w[w.section == 'D7*'].benefit > 0).sum())
    S['genes_positive_all7'] = sorted(w.groupby('gene').benefit.apply(lambda x: (x > 0).all()).pipe(lambda s: s[s].index.tolist()))
    S['mean_benefit_by_gene'] = w.groupby('gene').benefit.mean().round(4).to_dict()
    # benefit vs observed Moran's I (development, gene level)
    od = pd.read_csv(a.addon / 'Observed_Target_Descriptors.csv'); mo = od[od.section.isin(DEV)].groupby('gene').moran_I_rowstd.mean()
    db = dv.groupby('gene').benefit.mean(); x, y = mo.loc[T], db.loc[T]
    S['benefit_vs_moran_dev_pearson'] = float(pearsonr(x, y)[0]); S['benefit_vs_moran_dev_spearman'] = float(spearmanr(x, y)[0])
    pooled = dv.merge(od, on=['section', 'gene']); S['benefit_vs_moran_dev_gene_section_spearman'] = float(spearmanr(pooled.moran_I_rowstd, pooled.benefit)[0]); S['n_gene_section'] = len(pooled)
    # GU vs Ring1 per gene sign-flip tests on each evaluation group
    tests = []
    for grpname in ['Development', 'D7*', 'WT', 'KO']:
        sub = g[g.group == grpname]; p = sub.pivot_table(index='gene', columns='model', values=['MAE', 'Moran_abs_error'], aggfunc='mean')
        for met in ['MAE', 'Moran_abs_error']:
            for comp in ['Ring1', 'Ridge80', 'Ridge160']:
                d = (p[met]['GeneUtility_B50'] - p[met][comp]).loc[T]
                cat = pd.Series(d.values, index=[CAT[t] for t in T]).groupby(level=0).mean()
                tests.append(dict(group=grpname, metric=met, comparison=f'GeneUtility_B50 - {comp}', mean_diff=d.mean(), n_genes_GU_lower=int((d < 0).sum()), p_signflip_genes=signflip(d.values),
                                  p_signflip_categories=signflip(cat.values), n_categories=len(cat)))
    pd.DataFrame(tests).to_csv(a.out / 'Gene_Level_Tests.csv', index=False)
    # molecular association fidelity (91 pairs x 7 sections)
    pc = pd.read_csv(a.eval / 'Pair_Correlations_All_Models.csv.gz'); pc['err'] = pc.rho_pred - pc.rho_obs
    keep = ['Ridge80', 'Ridge160', 'Ring1', 'Ring2', 'SharedUtility_B50', 'CorrectionMagnitude_B50', 'GeneUtility_B50', 'StructureGeneUtility_B50']
    pk = pc[pc.model.isin(keep)]
    mol = pk.groupby('model').agg(abs_err=('err', lambda e: e.abs().mean()), signed_err=('err', 'mean'), pos_frac=('err', lambda e: (e > 0).mean()), n=('err', 'size'))
    at = pk[(pk.gene_a == 'Trem2') & (pk.gene_b == 'Apoe') | (pk.gene_a == 'Apoe') & (pk.gene_b == 'Trem2')]
    mol['apoe_trem2_abs_err'] = at.groupby('model').err.apply(lambda e: e.abs().mean()); mol['apoe_trem2_pred_mean'] = at.groupby('model').rho_pred.mean()
    mol['apoe_trem2_obs_mean'] = at.groupby('model').rho_obs.mean(); mol.to_csv(a.out / 'Molecular_Association_Fidelity.csv')
    # pairwise: how many pairs GU has lower abs error than Ring1 (section-averaged)
    pv = pk[pk.model.isin(['GeneUtility_B50', 'Ring1'])].assign(ae=lambda d: d.err.abs()).pivot_table(index=['gene_a', 'gene_b'], columns='model', values='ae', aggfunc='mean')
    S['pairs_GU_lower_abs_err_than_Ring1'] = int((pv.GeneUtility_B50 < pv.Ring1).sum()); S['pairs_total'] = len(pv)
    pv.to_csv(a.out / 'Pair_Error_GU_vs_Ring1.csv')
    # interface artefacts (primary study, from run)
    ie = pd.read_csv(a.run / 'GSE233814_strict_nested' / 'interface_error.csv')
    ie = ie[ie.model.isin(['GeneUtility_B50', 'StructureGeneUtility_B50', 'SharedUtility_B50', 'CorrectionMagnitude_B50'])]
    ie.groupby(['role', 'model'])[['n_directed_interface_edges', 'interface_error', 'baseline_same_edges', 'ring_same_edges']].mean().to_csv(a.out / 'Interface_Error_Summary.csv')
    # program recovery (single explicit definition): Spearman obs vs pred program score per section
    (a.out / 'key_numbers.json').write_text(json.dumps(S, indent=1, default=float)); print(json.dumps(S, indent=1, default=float))


if __name__ == '__main__':
    main()
