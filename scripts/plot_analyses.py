"""Analysis plots generated from run outputs.

Usage: python scripts/make_figures.py RUNS_DIR OUT_DIR
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, Normalize
from scipy.stats import spearmanr

RUNS = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
ADD, SUM, EXT = RUNS / 'addon_seed2026', RUNS / 'summary_seed2026', RUNS / 'extra_seed2026'
EVAL = RUNS / 'eval_seed2026'
if (RUNS / 'utility_and_biology').is_dir():
    ADD, SUM, EXT, EVAL = (RUNS / x for x in ('utility_and_biology', 'summary', 'extra_controls', 'evaluation'))
if 'apply_figure_style' in globals():
    apply_figure_style(sizes=(8, 7, 7))
else:
    plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'legend.frameon': False})
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.titlelocation'] = 'left'


def letter(ax, s, dx=-0.12, dy=1.04):
    if 'panel_letter' in globals(): panel_letter(ax, s, dx=dx, dy=dy, case='lower')
    else: ax.text(dx, dy, s, transform=ax.transAxes, fontweight='bold', fontsize=9, va='bottom')


T = 'C1qa C1qb C1qc Tyrobp Spi1 P2ry12 Hexb Trem2 Apoe Stat2 Ifit3 Gfap Plp1 Slc17a7'.split()
CAT = {'C1qa': 'Complement', 'C1qb': 'Complement', 'C1qc': 'Complement', 'Spi1': 'Myeloid', 'Tyrobp': 'Myeloid', 'Trem2': 'Myeloid', 'Hexb': 'Myeloid', 'P2ry12': 'Myeloid',
       'Stat2': 'Interferon', 'Ifit3': 'Interferon', 'Gfap': 'Astroglial–lipid', 'Apoe': 'Astroglial–lipid', 'Plp1': 'Myelin', 'Slc17a7': 'Neuronal'}
CATCOL = {'Complement': '#0072B2', 'Myeloid': '#009E73', 'Interferon': '#CC79A7', 'Astroglial–lipid': '#E69F00', 'Myelin': '#56B4E9', 'Neuronal': '#555555'}
SEC = ['Control', 'D1', 'D3', 'D7', 'D7*', 'WT', 'KO']; DEV = SEC[:4]
GROUPS = ['Development', 'D7*', 'WT', 'KO']
MCOL = {'Ridge80': '#8c8c8c', 'Ridge160': '#bdbdbd', 'Ring1': '#5e3c99', 'GeneUtility': '#1b9e77', 'StructureGeneUtility': '#66c2a5',
        'SharedUtility': '#e7298a', 'CorrectionMagnitude': '#d95f02', 'EntryMagnitude': '#a6761d', 'Random': '#666666', 'Ring2': '#9e9ac8'}
coords = pd.read_csv(ADD / 'Spot_Coordinates.csv.gz')
it = lambda g: f'$\\it{{{g}}}$'


def spotmap(ax, sec, values, cmap, norm, s=1.4):
    c = coords[coords.section == sec]
    ax.scatter(c.array_col, -c.array_row, c=values, cmap=cmap, norm=norm, s=s, marker='h', linewidths=0, rasterized=True)
    ax.set_aspect('equal'); ax.axis('off')


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf'); fig.savefig(OUT / f'{name}.png', dpi=300)
    from PIL import Image
    im = Image.open(OUT / f'{name}.png'); print(name, 'saved size (in):', round(im.size[0] / 300, 2), 'x', round(im.size[1] / 300, 2))
    rep = {}
    if 'render_check' in globals():
        found = render_check(fig, final_width_in=6.69, min_pt=6.5); rep = {k: [str(x) for x in v] for k, v in found.items() if v}
    plt.close(fig); return rep


def observed(sec):
    u = pd.read_csv(ADD / f'utility_scores_{sec.replace(chr(42), "star")}.csv.gz', usecols=['barcode', 'gene', 'observed', 'pred_Ridge80', 'pred_Ring1', 'score_GeneUtility'])
    return u


checks = {}
# ------------------------------------------------------------------ Figure 2
od = pd.read_csv(ADD / 'Observed_Target_Descriptors.csv'); nb = pd.read_csv(SUM / 'Neighbourhood_Benefit.csv')
fig = plt.figure(figsize=(6.69, 8.0))
gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.45, 1.05], hspace=0.45, wspace=0.34)
ax = fig.add_subplot(gs[0, :])
M = od.pivot(index='gene', columns='section', values='mean_log_norm').loc[T, SEC]
Z = M.sub(M.mean(1), axis=0).div(M.std(1, ddof=0), axis=0)
im = ax.imshow(Z.T.values, cmap='RdBu_r', norm=TwoSlopeNorm(0, -2.3, 2.3), aspect='auto')
for i in range(len(SEC)):
    for j in range(len(T)):
        ax.text(j, i, f'{M.values[j, i]:.2f}', ha='center', va='center', fontsize=6.5, color='white' if abs(Z.values[j, i]) > 1.5 else 'black')
ax.set_xticks(range(len(T)), [it(g) for g in T], rotation=40, ha='right'); ax.set_yticks(range(len(SEC)), SEC)
ax.axhline(3.5, color='k', lw=0.6); ax.axhline(4.5, color='k', lw=0.6)
ax.set_title('Observed abundance of the 14 targets differs between sections and studies')
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label('Gene-wise z-score'); cb.set_ticks([-2, 0, 2])
letter(ax, 'a', dx=-0.06)
# b: maps
sub = gs[1, :].subgridspec(4, 5, width_ratios=[1, 1, 1, 1, 0.06], wspace=0.02, hspace=0.05)
obs = {s: observed(s) for s in DEV}
for r, g in enumerate(['C1qa', 'Gfap', 'Plp1', 'Slc17a7']):
    vmax = max(np.quantile(obs[s].loc[obs[s].gene == g, 'observed'], 0.99) for s in DEV); norm = Normalize(0, vmax)
    for cidx, s in enumerate(DEV):
        a2 = fig.add_subplot(sub[r, cidx]); spotmap(a2, s, obs[s].loc[obs[s].gene == g, 'observed'].values, 'magma_r', norm)
        if r == 0: a2.set_title(s, loc='center')
        if cidx == 0:
            a2.text(-0.05, 0.5, it(g), transform=a2.transAxes, ha='right', va='center')
            if r == 0: letter(a2, 'b', dx=-0.35, dy=1.12)
    cax = fig.add_subplot(sub[r, 4]); cbb = fig.colorbar(plt.cm.ScalarMappable(norm, 'magma_r'), cax=cax); cbb.set_ticks([round(vmax, 1)])
fig.text(0.955, 0.55, 'log-normalized expression', fontsize=7, rotation=90, va='center')
# c: detection vs Moran
ax = fig.add_subplot(gs[2, 0])
d = od[od.section.isin(DEV)]
for g in T:
    q = d[d.gene == g]; ax.scatter(q.detection_fraction, q.moran_I_rowstd, s=9, color=CATCOL[CAT[g]], alpha=0.45, lw=0)
mm = d.groupby('gene')[['detection_fraction', 'moran_I_rowstd']].mean()
for g in T:
    ax.scatter(*mm.loc[g], s=26, color=CATCOL[CAT[g]], edgecolor='k', lw=0.4, zorder=3)
for g, off in [('Gfap', (-4, 4)), ('Apoe', (-4, -9)), ('Slc17a7', (-6, 5)), ('Plp1', (4, 3)), ('Ifit3', (-4, 3)), ('C1qa', (4, 2)), ('P2ry12', (4, -4))]:
    ax.annotate(it(g), mm.loc[g], xytext=off, textcoords='offset points', fontsize=7, ha='right' if off[0] < 0 else 'left')
ax.set_xlabel('Detection fraction'); ax.set_ylabel("Moran's I (row-standardized)")
ax.set_title('Spatial continuity tracks detection'); ax.margins(0.06); letter(ax, 'c')
handles = [plt.Line2D([], [], ls='', marker='o', color=v, label=k) for k, v in CATCOL.items()]
ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=7, handletextpad=0.1, columnspacing=0.6)
# d: benefit vs Moran
ax = fig.add_subplot(gs[2, 1])
bdev = nb[nb.section.isin(DEV)].groupby('gene').benefit.mean() * 1000; mo = mm.moran_I_rowstd
for g in T: ax.scatter(mo[g], bdev[g], s=26, color=CATCOL[CAT[g]], edgecolor='k', lw=0.4)
for g in ['Gfap', 'Apoe', 'Slc17a7', 'Trem2', 'Plp1', 'Ifit3', 'Spi1', 'P2ry12']:
    ax.annotate(it(g), (mo[g], bdev[g]), xytext=(4, -3) if g != 'Spi1' else (4, -8), textcoords='offset points', fontsize=7)
ax.axhline(0, color='0.6', lw=0.6, ls='--')
rho = spearmanr(mo[T], bdev[T]).correlation
ax.set_xlabel("Observed Moran's I (development mean)"); ax.set_ylabel('Neighbourhood benefit\n(Ridge80 − Ring1 MAE, ×10³)')
ax.set_title(f'Benefit rises with continuity (ρ = {rho:.2f})'); ax.margins(0.08); letter(ax, 'd')
checks['spatial_expression'] = save(fig, 'spatial_expression')

# ------------------------------------------------------------------ Figure 3
pm = pd.read_csv(ADD / 'Observed_Program_Maps.csv.gz'); ps = pd.read_csv(ADD / 'Observed_Program_Scores.csv')
PROG = ['Complement', 'Myeloid', 'Interferon', 'Astroglial_lipid']; PL = {'Complement': 'Complement', 'Myeloid': 'Myeloid', 'Interferon': 'Interferon', 'Astroglial_lipid': 'Astroglial–lipid'}
fig = plt.figure(figsize=(6.69, 7.2))
gs = fig.add_gridspec(2, 1, height_ratios=[1.9, 1.0], hspace=0.28)
sub = gs[0].subgridspec(4, 8, width_ratios=[1] * 7 + [0.07], wspace=0.02, hspace=0.04)
norm = TwoSlopeNorm(0, -1.5, 1.5)
for r, p in enumerate(PROG):
    for cidx, s in enumerate(SEC):
        a2 = fig.add_subplot(sub[r, cidx]); q = pm[(pm.program == p) & (pm.section == s)]
        c = coords[coords.section == s].merge(q[['barcode', 'score']], on='barcode', how='left')
        a2.scatter(c.array_col, -c.array_row, c=c.score.clip(-1.5, 1.5), cmap='RdBu_r', norm=norm, s=0.9, marker='h', lw=0, rasterized=True); a2.set_aspect('equal'); a2.axis('off')
        if r == 0: a2.set_title(s, loc='center')
        if cidx == 0:
            a2.text(-0.06, 0.5, PL[p], transform=a2.transAxes, ha='right', va='center', rotation=90)
            if r == 0: letter(a2, 'a', dx=-0.45, dy=1.15)
cax = fig.add_subplot(sub[:, 7]); cb = fig.colorbar(plt.cm.ScalarMappable(norm, 'RdBu_r'), cax=cax); cb.set_label('Program score (z)'); cb.set_ticks([-1.5, 0, 1.5])
sub2 = gs[1].subgridspec(1, 2, wspace=0.35)
ax = fig.add_subplot(sub2[0])
x = np.arange(len(SEC))
for k, p in enumerate(PROG):
    v = ps[ps.program == p].set_index('section').loc[SEC, 'mean_score']
    ax.scatter(x + (k - 1.5) * 0.17, v, s=18, color=list(CATCOL.values())[[0, 1, 2, 3][k]], label=PL[p], zorder=3)
ax.axhline(0, color='0.6', lw=0.6, ls='--'); ax.axvline(3.5, color='0.8', lw=0.6); ax.axvline(4.5, color='0.8', lw=0.6)
ax.set_xticks(x, SEC); ax.set_ylabel('Mean program score (z)'); ax.set_title('Mean score differs between sections')
ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(1.15, -0.16), ncol=4, handletextpad=0.1, columnspacing=0.8); letter(ax, 'b')
ax = fig.add_subplot(sub2[1])
for k, p in enumerate(PROG):
    v = ps[ps.program == p].set_index('section').loc[SEC, 'moran_I_rowstd']
    ax.scatter(x + (k - 1.5) * 0.17, v, s=18, color=list(CATCOL.values())[k], zorder=3)
ax.axvline(3.5, color='0.8', lw=0.6); ax.axvline(4.5, color='0.8', lw=0.6)
ax.set_xticks(x, SEC); ax.set_ylabel("Moran's I of program score"); ax.set_title('Interferon scores are least continuous'); ax.set_ylim(bottom=0); letter(ax, 'c')
checks['expression_programs'] = save(fig, 'expression_programs')

# ------------------------------------------------------------------ Figure 4
ta = pd.read_csv(ADD / 'TF_Transcript_Associations.csv'); lr = pd.read_csv(ADD / 'Candidate_LR_Codetection.csv')
pc = pd.read_csv(EVAL / 'Pair_Correlations_All_Models.csv.gz'); pc = pc[pc.model.isin(['Ridge80', 'Ridge160', 'Ring1', 'GeneUtility_B50', 'StructureGeneUtility_B50'])]
fig = plt.figure(figsize=(6.69, 7.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1.0], hspace=0.5, wspace=0.55)
ax = fig.add_subplot(gs[0, 0])
others = [g for g in T if g not in ('Spi1', 'Stat2')]
H = np.vstack([ta[ta.tf_transcript == tf].pivot(index='target', columns='section', values='spearman').loc[others, SEC].values for tf in ('Spi1', 'Stat2')])
im = ax.imshow(H, cmap='RdBu_r', norm=TwoSlopeNorm(0, -0.5, 0.5), aspect='auto')
ax.set_yticks(range(2 * len(others)), [it(g) for g in others] * 2); ax.set_xticks(range(len(SEC)), SEC, rotation=40, ha='right')
ax.axhline(len(others) - 0.5, color='k', lw=0.8)
ax.text(-3.2, len(others) / 2 - 0.5, it('Spi1'), rotation=90, va='center', ha='center'); ax.text(-3.2, len(others) * 1.5 - 0.5, it('Stat2'), rotation=90, va='center', ha='center')
ax.set_title('Spearman ρ with TF transcripts'); cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02); cb.set_ticks([-0.5, 0, 0.5]); letter(ax, 'a', dx=-0.55)
ax = fig.add_subplot(gs[0, 1])
lr['pair'] = lr.ligand + '–' + lr.receptor; pairs = list(dict.fromkeys(lr.pair)); lr['ratio'] = lr.co_detection / lr.expected_if_independent
for i, p in enumerate(pairs):
    q = lr[lr.pair == p].set_index('section').loc[SEC]
    sc = ax.scatter(range(len(SEC)), [i] * len(SEC), s=6 + 110 * q.co_detection, c=q.spearman, cmap='RdBu_r', norm=TwoSlopeNorm(0, -0.35, 0.35), edgecolor='k', lw=0.3)
ax.set_yticks(range(len(pairs)), [it(p.split('–')[0]) + '–' + it(p.split('–')[1]) for p in pairs]); ax.set_xticks(range(len(SEC)), SEC, rotation=40, ha='right'); ax.invert_yaxis()
ax.set_title('Candidate ligand–receptor co-detection'); cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02); cb.set_label('Spearman ρ'); cb.set_ticks([-0.3, 0, 0.3])
for v in (0.1, 0.5, 0.9): ax.scatter([], [], s=6 + 110 * v, color='w', edgecolor='k', lw=0.3, label=f'{int(v * 100)}%')
ax.legend(title='Co-detection', loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=7, title_fontsize=7); ax.margins(x=0.06, y=0.05); letter(ax, 'b', dx=-0.42)
ax = fig.add_subplot(gs[1, 0])
at = pc[((pc.gene_a == 'Trem2') & (pc.gene_b == 'Apoe')) | ((pc.gene_a == 'Apoe') & (pc.gene_b == 'Trem2'))]
obsr = at[at.model == 'Ring1'].set_index('section').loc[SEC, 'rho_obs']
ax.plot(range(len(SEC)), obsr, 'k_', ms=12, mew=1.6, label='Observed', zorder=4)
for k, (mname, lab) in enumerate([('Ridge80', 'Ridge80'), ('Ring1', 'Ring1'), ('GeneUtility_B50', 'GeneUtility')]):
    v = at[at.model == mname].set_index('section').loc[SEC, 'rho_pred']
    ax.scatter(np.arange(len(SEC)) + (k - 1) * 0.18, v, s=16, color=MCOL[lab], label=lab, zorder=3)
ax.set_xticks(range(len(SEC)), SEC); ax.set_ylabel(f'Spearman ρ ({it("Apoe")}–{it("Trem2")})'); ax.axhline(0, color='0.7', lw=0.5)
ax.set_title(f'{it("Apoe")}–{it("Trem2")} correlation is inflated'); ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=4, handletextpad=0.1, columnspacing=0.7); letter(ax, 'c')
ax = fig.add_subplot(gs[1, 1])
order = [('Ridge80', 'Ridge80'), ('Ridge160', 'Ridge160'), ('Ring1', 'Ring1'), ('GeneUtility_B50', 'GeneUtility'), ('StructureGeneUtility_B50', 'StructureGeneUtility')]
data = [(pc[pc.model == mname].rho_pred - pc[pc.model == mname].rho_obs).values for mname, _ in order]
bp = ax.boxplot(data, vert=False, widths=0.55, showfliers=False, patch_artist=True, medianprops=dict(color='k'))
for patch, (_, lab) in zip(bp['boxes'], order): patch.set_facecolor(MCOL[lab]); patch.set_alpha(0.75)
for i, dd in enumerate(data): ax.text(0.98, i + 1.32, f'mean |e| {np.mean(np.abs(dd)):.3f}', transform=ax.get_yaxis_transform(), va='center', ha='right', fontsize=7)
ax.set_yticks(range(1, 6), ['Ridge80', 'Ridge160', 'Ring1', 'GeneUtility', 'Structure-\nGeneUtility']); ax.axvline(0, color='0.6', lw=0.6, ls='--')
ax.set_xlabel('Predicted − observed Spearman ρ\n(91 pairs × 7 sections)'); ax.set_title('All models inflate pair correlations'); letter(ax, 'd', dx=-0.42)
checks['molecular_associations'] = save(fig, 'molecular_associations')

# ------------------------------------------------------------------ Figure 5
gm = pd.read_csv(SUM / 'Group_Metrics_All_Models.csv'); cov = pd.read_csv(SUM / 'Coverage_Curves.csv'); ur = pd.read_csv(ADD / 'Utility_Ranking_Section.csv')
ex = pd.read_csv(EXT / 'Extra_Controls_Gene_Metrics.csv'); G7 = {**{s: 'Development' for s in DEV}, 'D7*': 'D7*', 'WT': 'WT', 'KO': 'KO'}; ex['group'] = ex.section.map(G7)
exs = ex.groupby(['group', 'control', 'draw', 'section'])[['MAE', 'Moran_abs_error']].mean().groupby(['group', 'control', 'draw']).mean().reset_index()
fig = plt.figure(figsize=(6.69, 8.8))
gs = fig.add_gridspec(4, 2, height_ratios=[1.35, 1.0, 1.0, 1.1], hspace=0.62, wspace=0.42)
sub = gs[0, :].subgridspec(3, 6, width_ratios=[1, 1, 1, 1, 1, 0.05], wspace=0.03, hspace=0.08)
u = observed('D7*'); n = len(u) // 14; B = u.pred_Ridge80.values.reshape(n, 14); N = u.pred_Ring1.values.reshape(n, 14)
S = u.score_GeneUtility.values.reshape(n, 14); K = int(np.ceil(0.5 * n - 1e-12)) * 14
msk = np.zeros(S.size, bool); msk[np.argsort(-S.ravel(), kind='stable')[:K]] = True; msk = msk.reshape(S.shape); GU = np.where(msk, N, B)
Y = u.observed.values.reshape(n, 14)
for r, g in enumerate(['C1qa', 'Trem2', 'Gfap']):
    j = T.index(g); vmax = np.quantile(Y[:, j], 0.99); norm = Normalize(0, vmax)
    for cidx, (lab, v) in enumerate([('Observed', Y[:, j]), ('Ridge80', B[:, j]), ('Ring1', N[:, j]), ('GeneUtility', GU[:, j]), ('Corrected entries', msk[:, j].astype(float))]):
        a2 = fig.add_subplot(sub[r, cidx])
        spotmap(a2, 'D7*', v, 'Greys' if cidx == 4 else 'magma_r', Normalize(-0.3, 1.3) if cidx == 4 else norm, s=1.6)
        if r == 0: a2.set_title(lab, loc='center')
        if cidx == 0:
            a2.text(-0.05, 0.5, it(g), transform=a2.transAxes, ha='right', va='center')
            if r == 0: letter(a2, 'a', dx=-0.35, dy=1.15)
    cax = fig.add_subplot(sub[r, 5]); cb = fig.colorbar(plt.cm.ScalarMappable(norm, 'magma_r'), cax=cax); cb.set_ticks([round(vmax, 1)])
# b benefit heatmap
ax = fig.add_subplot(gs[1:3, 0])
Bm = nb.pivot(index='gene', columns='section', values='benefit').loc[T, SEC] * 1000
im = ax.imshow(Bm.values, cmap='PuOr', norm=TwoSlopeNorm(0, -120, 120), aspect='auto')
for i in range(len(T)):
    for j in range(len(SEC)):
        ax.text(j, i, f'{Bm.values[i, j]:.0f}', ha='center', va='center', fontsize=7, color='white' if abs(Bm.values[i, j]) > 80 else 'black')
ax.set_yticks(range(len(T)), [it(g) for g in T]); ax.set_xticks(range(len(SEC)), SEC); ax.xaxis.tick_top()
ax.set_title('Neighbourhood benefit (MAE ×10³)'); cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, location='bottom', aspect=30); cb.set_label('Ridge80 − Ring1 MAE (×10³)'); cb.set_ticks([-100, 0, 100]); letter(ax, 'b', dx=-0.3)
# c null controls
ax = fig.add_subplot(gs[1, 1])
xg = np.arange(len(GROUPS))
for k, (mname, lab, col) in enumerate([('Ridge80', 'Ridge80', MCOL['Ridge80']), ('Ridge160', 'Ridge160', MCOL['Ridge160']), ('Ring1', 'Ring1', MCOL['Ring1'])]):
    v = gm[gm.model == mname].set_index('group').loc[GROUPS, 'MAE']; ax.scatter(xg + (k - 2) * 0.15, v, s=20, color=col, label=lab, zorder=3, edgecolor='k', lw=0.3)
for k, (ctl, lab, col) in enumerate([('PermutedRing1', 'Permuted neighbours (10)', '#d95f02'), ('RewiredRing1', 'Rewired graph (10)', '#7570b3')]):
    for gi, grp in enumerate(GROUPS):
        v = exs[(exs.control == ctl) & (exs.group == grp)].MAE
        ax.scatter(np.full(len(v), gi + (k + 1) * 0.15), v, s=7, color=col, alpha=0.7, label=lab if gi == 0 else None)
ax.set_xticks(xg, GROUPS); ax.set_ylabel('MAE'); ax.set_title('Gains need the true tissue graph')
ax.set_ylim(0.312, 0.41); ax.legend(fontsize=7, loc='upper right', ncol=2, handletextpad=0.1, labelspacing=0.2, columnspacing=0.5); letter(ax, 'c')
# d utility ranking AUROC
ax = fig.add_subplot(gs[2, 1])
meths = [('GeneUtility', 'GeneUtility'), ('StructureGeneUtility', 'StructureGeneUtility'), ('SharedUtility', 'SharedUtility'), ('CorrectionMagnitude', 'CorrectionMagnitude'), ('EntryMagnitude', 'EntryMagnitude')]
for k, (mname, lab) in enumerate(meths):
    v = ur[ur.method == mname].set_index('section').loc[SEC, 'AUROC_pooled']
    ax.scatter(np.arange(len(SEC)) + (k - 2) * 0.13, v, s=12, color=MCOL[lab], label=lab.replace('StructureGeneUtility', 'Structure-GU') + ('*' if lab == 'EntryMagnitude' else ''), zorder=3)
ax.axhline(0.5, color='0.6', lw=0.6, ls='--'); ax.set_xticks(range(len(SEC)), SEC); ax.set_ylabel('AUROC for u > 0')
ax.set_title('Utility scores rank entries weakly'); ax.legend(fontsize=7, ncol=2, loc='upper left', handletextpad=0.1, labelspacing=0.2, columnspacing=0.5); ax.set_ylim(0.44, 0.68); letter(ax, 'd')
# e,f trade-off curves dev and WT
emc = exs[exs.control.str.startswith('EntryMagnitude')].copy(); emc['budget'] = emc.control.str.extract(r'_B(\d+)')[0].astype(int)
for pi, (grp, lt) in enumerate([('Development', 'e'), ('WT', 'f')]):
    ax = fig.add_subplot(gs[3, pi])
    for pol, lab, ls in [('GeneUtility', 'GeneUtility', '-'), ('StructureGeneUtility', 'StructureGeneUtility', '-'), ('SharedUtility', 'SharedUtility', '-'),
                         ('CorrectionMagnitude', 'CorrectionMagnitude', '-'), ('Random (mean of 20)', 'Random', ':')]:
        q = cov[(cov.group == grp) & (cov.policy == pol)].sort_values('budget')
        ax.plot(q.Moran_abs_error, q.MAE, ls, marker='o', ms=2.5, lw=1, color=MCOL[lab], label=lab.replace('StructureGeneUtility', 'Structure-GU'))
        if pol == 'GeneUtility':
            b50 = q[q.budget == 50]; ax.scatter(b50.Moran_abs_error, b50.MAE, s=40, facecolor='none', edgecolor=MCOL[lab], lw=1.2, zorder=4)
    q = emc[emc.group == grp].sort_values('budget'); ax.plot(q.Moran_abs_error, q.MAE, '--', marker='o', ms=2.5, lw=1, color=MCOL['EntryMagnitude'], label='EntryMagnitude*')
    r160 = gm[(gm.model == 'Ridge160') & (gm.group == grp)]; ax.scatter(r160.Moran_abs_error, r160.MAE, marker='s', s=18, color=MCOL['Ridge160'], edgecolor='k', lw=0.3, label='Ridge160')
    r80 = gm[(gm.model == 'Ridge80') & (gm.group == grp)].iloc[0]; r1 = gm[(gm.model == 'Ring1') & (gm.group == grp)].iloc[0]
    ax.annotate('Ridge80 (0%)', (r80.Moran_abs_error, r80.MAE), xytext=(5, 0), textcoords='offset points', fontsize=7, ha='left')
    ax.annotate('Ring1 (100%)', (r1.Moran_abs_error, r1.MAE), xytext=(-2, 5), textcoords='offset points', fontsize=7, ha='right')
    ax.set_xlabel("Moran's I absolute error"); ax.set_ylabel('MAE'); ax.margins(0.08)
    ax.set_title(f'{"Development (LOSO)" if grp == "Development" else "Independent WT"}: error trade-off')
    if pi == 0: hh, ll = ax.get_legend_handles_labels()
    letter(ax, lt)
fig.legend(hh, ll, loc='lower center', bbox_to_anchor=(0.5, -0.035), ncol=4, fontsize=7, handletextpad=0.3, columnspacing=1.0)
checks['model_evaluation'] = save(fig, 'model_evaluation')
(OUT / 'render_checks.json').write_text(json.dumps(checks, indent=1)); print(json.dumps(checks, indent=1))
