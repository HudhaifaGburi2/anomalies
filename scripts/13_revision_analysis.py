"""Tables, statistics and the robustness figure for the revision (reviewer comments 3 and 4).

Inputs : results/runs/sota_*.json      (12_sota_baselines.py: MAML, ANIL, Pooled, Pooled+FT, 10 seeds, both protocols)
         results/runs/sota_free.json   (label-free and per-task methods: Max |z|, LogReg, Isolation Forest,
                                        autoencoder, DevNet; identical in both protocols)
         results/runs/main_*.json      (10_maml_tcm_full.py: ProtoNet and FOMAML of the original Table 1)
Outputs: results/13_revision_tables.md, figures/fig_robustness.{png,svg}

Statistics as in 11_analyse.py (Wilcoxon over the 15 faults, Holm across comparisons, t-interval over seeds),
plus a bootstrap 95% interval over faults of the paired AUPRC difference MAML - method.
Usage: python 13_revision_analysis.py results/runs revision/figures results/13_revision_tables.md
"""
import sys, json, glob, os
from collections import defaultdict
import numpy as np
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

RUNS, FIG, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(FIG, exist_ok=True)
KS = (1, 5, 10); METRICS = ('AUPRC', 'AUROC', 'F1max', 'TPR@1%FPR')
G = {s: defaultdict(dict) for s in ('stand', 'family')}       # G[setting][method][seed] = {"fault|K": [...]}
for f in sorted(glob.glob(f"{RUNS}/sota_*.json")):
    d = json.load(open(f)); a = d['args']
    for m, bs in d['results'].items():
        for s, r in bs.items():
            for st in (('stand', 'family') if a['label_free_only'] else (a['setting'],)): G[st][m][int(s)] = r
for f in sorted(glob.glob(f"{RUNS}/main_*.json")):           # ProtoNet / FOMAML from the original runs (AUPRC, AUROC only)
    d = json.load(open(f))
    for m in ('ProtoNet', 'FOMAML'):
        for s, r in d['results'].get(m, {}).items(): G[d['args']['setting']][m][int(s)] = r

def table(g, m, k, i=0):
    seeds = sorted(g[m]); faults = sorted({key.split('|')[0] for key in g[m][seeds[0]] if key.endswith(f'|{k}')})
    M = np.array([[g[m][s][f"{a}|{k}"][i] for a in faults] for s in seeds]); return faults, M.mean(0), M.mean(1)
def ci(x):
    return x.mean(), (stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.)
def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (len(ps) - r) * ps[i])); adj[i] = run
    return adj
def boot(d, n=10000, rs=np.random.RandomState(0)):
    b = d[rs.randint(0, len(d), (n, len(d)))].mean(1); return np.percentile(b, [2.5, 97.5])

ORDER = ['Max |z| (no fault labels)', 'Isolation Forest', 'Autoencoder', 'LogReg on support', 'DevNet', 'Pooled, no adaptation',
         'Pooled + fine-tune', 'ProtoNet', 'FOMAML', 'ANIL', 'MAML']
L = []; P = lambda *s: L.append(' '.join(str(x) for x in s))
NAME = {'stand': 'New variation', 'family': 'New category'}
for st in ('stand', 'family'):
    g = G[st]; ms = [m for m in ORDER if m in g]
    P(f"\n### {NAME[st]}: AUPRC, mean over 15 faults (± 95% CI over seeds; n seeds)\n")
    P('| Method | n | ' + ' | '.join(f'K={k}' for k in KS) + ' |'); P('|---|---|' + '---|' * len(KS))
    for m in ms: P(f'| {m} | {len(g[m])} | ' + ' | '.join('%.3f ± %.3f' % ci(table(g, m, k)[2]) for k in KS) + ' |')
    P(f"\n### {NAME[st]}: MAML vs method, AUPRC: mean Δ, bootstrap 95% CI over faults, wins/losses (|Δ|>0.005), Holm-adjusted Wilcoxon p\n")
    P('| vs | ' + ' | '.join(f'K={k}' for k in KS) + ' |'); P('|---|' + '---|' * len(KS))
    others = [m for m in ms if m != 'MAML']; rows = {m: [] for m in others}
    for k in KS:
        _, mm, _ = table(g, 'MAML', k); ps = []
        for m in others:
            _, bb, _ = table(g, m, k); d = mm - bb; p = stats.wilcoxon(mm, bb).pvalue if np.any(np.abs(d) > 0) else 1.
            rows[m].append([d.mean(), *boot(d), (d > .005).sum(), (d < -.005).sum(), p]); ps.append(p)
        for m, p in zip(others, holm(np.array(ps))): rows[m][-1][-1] = p
    for m, r in rows.items(): P(f'| {m} | ' + ' | '.join(f'{d:+.3f} [{lo:+.3f},{hi:+.3f}] {w}/{l} p={p:.3g}' for d, lo, hi, w, l, p in r) + ' |')
    P(f"\n### {NAME[st]}: all metrics at K=5 (mean ± 95% CI over seeds)\n")
    P('| Method | ' + ' | '.join(METRICS) + ' | adapt ms |'); P('|---|' + '---|' * (len(METRICS) + 1))
    for m in ms:
        n = len(next(iter(g[m].values()))[f"{table(g, m, 5)[0][0]}|5"])   # 5 = [AP, AUROC, F1, TPR, sec]; 3 = [AP, AUROC, sec]
        cells = ['%.3f ± %.3f' % ci(table(g, m, 5, i)[2]) if (n == 5 or i < 2) else '–' for i in range(4)]
        tm = 1000 * np.mean([v[-1] for s in g[m].values() for key, v in s.items() if key.endswith('|5')])
        P(f'| {m} | ' + ' | '.join(cells) + f' | {tm:.1f} |')
    P(f"\n### {NAME[st]}: per-seed spread of MAML AUPRC at K=5: min {table(g,'MAML',5)[2].min():.3f}, max {table(g,'MAML',5)[2].max():.3f}, sd {table(g,'MAML',5)[2].std(ddof=1):.4f}")
    P(f"### {NAME[st]}: per-fault MAML AUPRC at K=5: min {table(g,'MAML',5)[1].min():.3f} ({table(g,'MAML',5)[0][int(np.argmin(table(g,'MAML',5)[1]))]}), median {np.median(table(g,'MAML',5)[1]):.3f}")

# ---- robustness figure: paired per-fault differences MAML - method at K=5, both protocols
COMP = [('Pooled + fine-tune', '#eb6834', 's'), ('DevNet', '#8a5cd6', 'P'), ('ANIL', '#1baf7a', '^'), ('Max |z| (no fault labels)', '#52514e', 'D')]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e'})
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True)
for ax, st in zip(axs, ('stand', 'family')):
    g = G[st]; _, mm, _ = table(g, 'MAML', 5)
    for j, (m, c, mk) in enumerate(COMP):
        if m not in g: continue
        d = mm - table(g, m, 5)[1]; lo, hi = boot(d); x = j + np.random.RandomState(j).uniform(-.15, .15, len(d))
        ax.scatter(x, d, s=10, color=c, marker=mk, alpha=.75, lw=0)
        ax.errorbar(j + .3, d.mean(), yerr=[[d.mean() - lo], [hi - d.mean()]], color=c, marker='o', ms=4, capsize=2, lw=1.4)
    ax.axhline(0, color='#0b0b0b', lw=.7); ax.set_xticks(range(len(COMP)))
    ax.set_xticklabels(['fine-tune', 'DevNet', 'ANIL', 'Max |z|'], fontsize=7); ax.grid(axis='y', color='#e4e3df', lw=.6)
    ax.set_title(f"({'a' if st == 'stand' else 'b'}) {NAME[st]}, K = 5", fontsize=7, loc='left')
axs[0].set_ylabel('AUPRC(MAML) − AUPRC(method)\nper held-out fault')
fig.savefig(f"{FIG}/fig_robustness.svg", bbox_inches='tight'); fig.savefig(f"{FIG}/fig_robustness.png", dpi=300, bbox_inches='tight')
open(OUT, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
print('\nseeds per method:', {st: {m: len(v) for m, v in G[st].items()} for st in G})

# ---- combined figure for the camera-ready (saves space): top = K sweep (as 11_analyse.py), bottom = robustness
M = {s: defaultdict(dict) for s in ('stand', 'family')}
for f in sorted(glob.glob(f"{RUNS}/main_*.json")):
    d = json.load(open(f))
    for m, bs in d['results'].items():
        for s, r in bs.items(): M[d['args']['setting']][m][int(s)] = r
COL = {'MAML': '#2a78d6', 'Pooled + fine-tune': '#eb6834', 'FOMAML': '#1baf7a', 'ProtoNet': '#eda100', 'LogReg on support': '#e87ba4'}
MK = {'MAML': 'o', 'Pooled + fine-tune': 's', 'FOMAML': '^', 'ProtoNet': 'D', 'LogReg on support': 'v'}
KSW = (1, 2, 5, 10, 20)
plt.rcParams.update({'font.size': 6, 'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5, 'axes.titlesize': 6})
fig, axs = plt.subplots(2, 2, figsize=(3.65, 2.45), gridspec_kw=dict(hspace=.7, wspace=.28))   # printed size: 0.76 x LNCS text width
for c, st in enumerate(('stand', 'family')):
    ax = axs[0, c]; g = M[st]
    for m in ('LogReg on support', 'ProtoNet', 'FOMAML', 'Pooled + fine-tune', 'MAML'):
        mu = [np.mean(table(g, m, k)[2]) for k in KSW]; h = [ci(table(g, m, k)[2])[1] for k in KSW]
        ax.errorbar(KSW, mu, yerr=h, color=COL[m], marker=MK[m], ms=2.2, lw=1.0, capsize=1.2, label=m.replace(' on support', ''))
    for m, ls in (('Max |z| (no fault labels)', '--'), ('Pooled, no adaptation', ':')):
        ax.axhline(np.mean(table(g, m, 1)[2]), color='#52514e', ls=ls, lw=1, label=m.replace(' (no fault labels)', '').replace(', no adaptation', ''))
    ax.set_xscale('log'); ax.set_xticks(KSW); ax.set_xticklabels(KSW); ax.set_xlabel('K', labelpad=1)
    ax.set_title(f"({'a' if c == 0 else 'b'}) {NAME[st]}", fontsize=6, loc='left'); ax.grid(axis='y', color='#e4e3df', lw=.6)
    ax.set_ylim(.3 if c == 0 else .3, 1.0)
axs[0, 0].set_ylabel('AUPRC')
h, l = axs[0, 1].get_legend_handles_labels(); fig.legend(h, l, fontsize=5, frameon=False, loc='upper center', ncol=4, bbox_to_anchor=(.5, .02), columnspacing=.8, handlelength=1.6)
for c, st in enumerate(('stand', 'family')):
    ax = axs[1, c]; g = G[st]; _, mm, _ = table(g, 'MAML', 5)
    for j, (m, col, mk) in enumerate(COMP):
        d = mm - table(g, m, 5)[1]; lo, hi = boot(d); x = j + np.random.RandomState(j).uniform(-.15, .15, len(d))
        ax.scatter(x, d, s=4, color=col, marker=mk, alpha=.75, lw=0)
        ax.errorbar(j + .3, d.mean(), yerr=[[d.mean() - lo], [hi - d.mean()]], color=col, marker='o', ms=2.5, capsize=1.2, lw=1.0)
    ax.axhline(0, color='#0b0b0b', lw=.7); ax.set_xticks(range(len(COMP))); ax.set_xticklabels(['FT', 'DevNet', 'ANIL', 'Max |z|'])
    ax.grid(axis='y', color='#e4e3df', lw=.6); ax.set_title(f"({'c' if c == 0 else 'd'}) {NAME[st]}, K = 5", fontsize=6, loc='left')
axs[1, 0].set_ylabel('Δ AUPRC (MAML − method)')
fig.savefig(f"{FIG}/fig_results.svg", bbox_inches='tight'); fig.savefig(f"{FIG}/fig_results.png", dpi=300, bbox_inches='tight')
