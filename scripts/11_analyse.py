"""Pool the shards written by 10_maml_tcm_full.py and make the paper's tables, statistics and figures.

Statistics
    primary  : Wilcoxon signed-rank test over the 15 held-out faults (each fault = mean over seeds and
               support draws), MAML against every other method, per K; Holm correction across methods.
    secondary: mean over faults per seed -> mean and 95% t-interval over seeds.
Faults in the same fold share one trained model, so the 15 faults are not fully independent; this is
why both views are reported.

Usage: python 11_analyse.py results/runs draft/figures results/11_tables.md
"""
import sys, json, glob, os, re
from collections import defaultdict
import numpy as np
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

RUNS, FIG, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(FIG, exist_ok=True)
MAIN = ['Max |z| (no fault labels)', 'LogReg on support', 'Pooled, no adaptation', 'Pooled + fine-tune', 'ProtoNet', 'FOMAML', 'MAML']
KS = (1, 5, 10)

# ---------------------------------------------------------------- load and pool shards
G = defaultdict(lambda: defaultdict(dict))      # G[(setting, aug, summary, kind)][method][seed] = {"fault|K": [ap, auroc, sec]}
for f in sorted(glob.glob(f"{RUNS}/*.json")):
    if 'smoke' in f: continue
    d = json.load(open(f)); a = d['args']; kind = 'main' if os.path.basename(f).startswith('main') else 'abl'
    for m, by_seed in d['results'].items():
        for s, r in by_seed.items(): G[(a['setting'], a['aug'], a['summary'], kind)][m][int(s)] = r

def table(g, m, k, metric=0):
    """per-fault (mean over seeds) and per-seed (mean over faults) values of one method at one K"""
    seeds = sorted(g[m]); faults = sorted({key.split('|')[0] for key in g[m][seeds[0]] if key.endswith(f'|{k}')})
    M = np.array([[g[m][s][f"{a}|{k}"][metric] for a in faults] for s in seeds])        # seeds x faults
    return faults, M.mean(0), M.mean(1)

def ci(x):
    h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.
    return x.mean(), h

def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (len(ps) - r) * ps[i])); adj[i] = run
    return adj

L = []; P = lambda *s: L.append(' '.join(str(x) for x in s).replace('Max |z|', r'Max \|z\|'))
NAME = {'stand': 'New variation (one stand held out)', 'family': 'New category (one fault family held out)'}
SHORT = {'stand': '(a) New variation: unseen stand', 'family': '(b) New category: unseen fault category'}

for setting in ('stand', 'family'):
    g = G.get((setting, True, True, 'main'))
    if not g: continue
    nseed = len(g['MAML'])
    for metric, mname in ((0, 'AUPRC'), (1, 'AUROC')):
        P(f"\n### {NAME[setting]}: {mname}, mean over 15 held-out faults, {nseed} seeds (± 95% CI over seeds)\n")
        P('| Method | ' + ' | '.join(f'K={k}' for k in KS) + ' |'); P('|---|' + '---|' * len(KS))
        for m in MAIN:
            if m not in g: continue
            P(f'| {m} | ' + ' | '.join('%.3f ± %.3f' % ci(table(g, m, k, metric)[2]) for k in KS) + ' |')
    P(f"\n### {NAME[setting]}: MAML vs each method, Wilcoxon signed-rank over faults (AUPRC), Holm-adjusted p\n")
    P('| Compared with | ' + ' | '.join(f'K={k}: Δ, wins/losses, p' for k in KS) + ' |'); P('|---|' + '---|' * len(KS))
    rows = {m: [] for m in MAIN if m in g and m != 'MAML'}
    for k in KS:
        _, mm, _ = table(g, 'MAML', k); ps = []
        for m in rows:
            _, bb, _ = table(g, m, k); d = mm - bb
            p = stats.wilcoxon(mm, bb).pvalue if np.any(np.abs(d) > 0) else 1.0
            rows[m].append([d.mean(), (d > .005).sum(), (d < -.005).sum(), p]); ps.append(p)
        for m, p in zip(rows, holm(np.array(ps))): rows[m][-1][3] = p
    for m, r in rows.items(): P(f'| {m} | ' + ' | '.join(f'{d:+.3f}, {w}/{l}, p={p:.3g}' for d, w, l, p in r) + ' |')
    P(f"\n### {NAME[setting]}: per fault, AUPRC at K=5 (mean over seeds)\n")
    ms = [m for m in MAIN if m in g]; faults = table(g, 'MAML', 5)[0]
    P('| Fault | ' + ' | '.join(ms) + ' |'); P('|---|' + '---|' * len(ms))
    vals = {m: table(g, m, 5)[1] for m in ms}
    for i, a in enumerate(faults): P(f'| {a} | ' + ' | '.join('%.3f' % vals[m][i] for m in ms) + ' |')
    P(f"\n### {NAME[setting]}: adaptation time per new fault (K=5, CPU, ms)\n")
    for m in ms: P(f"- {m}: {1000 * np.mean([v[2] for s in g[m].values() for key, v in s.items() if key.endswith('|5')]):.2f} ms")

# ---------------------------------------------------------------- ablation
P("\n### Ablation: AUPRC (mean over faults, seeds 0-2)\n")
P('| Setting | Stand augmentation | Summary inputs | Method | K=1 | K=5 | K=10 |'); P('|---|---|---|---|---|---|---|')
for setting in ('stand', 'family'):
    for aug, summ in ((False, False), (False, True), (True, False), (True, True)):
        g = G.get((setting, aug, summ, 'abl')) or G.get((setting, aug, summ, 'main'))
        if not g: continue
        for m in ('Pooled, no adaptation', 'Pooled + fine-tune', 'MAML'):
            v = [np.mean([np.mean([g[m][s][key][0] for key in g[m][s] if key.endswith(f'|{k}')]) for s in sorted(g[m]) if s < 3]) for k in KS]
            P(f"| {setting} | {'yes' if aug else 'no'} | {'yes' if summ else 'no'} | {m} | " + ' | '.join('%.3f' % x for x in v) + ' |')

# ---------------------------------------------------------------- figures (validated categorical palette, light surface)
COL = {'MAML': '#2a78d6', 'Pooled + fine-tune': '#eb6834', 'FOMAML': '#1baf7a', 'ProtoNet': '#eda100', 'LogReg on support': '#e87ba4'}
MK = {'MAML': 'o', 'Pooled + fine-tune': 's', 'FOMAML': '^', 'ProtoNet': 'D', 'LogReg on support': 'v'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#52514e', 'axes.labelcolor': '#0b0b0b', 'xtick.color': '#52514e', 'ytick.color': '#52514e'})
def save(fig, name):
    fig.savefig(f"{FIG}/{name}.svg", bbox_inches='tight'); fig.savefig(f"{FIG}/{name}.png", dpi=300, bbox_inches='tight'); plt.close(fig)

KSW = (1, 2, 5, 10, 20)
fig, axs = plt.subplots(1, 2, figsize=(4.8, 2.3), sharey=False)
for ax, setting in zip(axs, ('stand', 'family')):
    g = G.get((setting, True, True, 'main'))
    if not g: continue
    for m in ('LogReg on support', 'ProtoNet', 'FOMAML', 'Pooled + fine-tune', 'MAML'):
        mu = [np.mean(table(g, m, k)[2]) for k in KSW]; lo = [ci(table(g, m, k)[2])[1] for k in KSW]
        ax.errorbar(KSW, mu, yerr=lo, color=COL[m], marker=MK[m], ms=4, lw=1.5, capsize=2, label=m)
    for m, ls in (('Max |z| (no fault labels)', '--'), ('Pooled, no adaptation', ':')):
        ax.axhline(np.mean(table(g, m, 1)[2]), color='#52514e', ls=ls, lw=1, label=m)
    ax.set_xscale('log'); ax.set_xticks(KSW); ax.set_xticklabels(KSW); ax.set_xlabel('K (labelled faulty coils)')
    ax.set_title(SHORT[setting], fontsize=7, loc='left'); ax.grid(axis='y', color='#e4e3df', lw=.6)
axs[0].set_ylabel('AUPRC on unseen faults'); axs[0].set_ylim(bottom=max(0, axs[0].get_ylim()[0]))
h, l = axs[1].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(.5, -.24), fontsize=6, columnspacing=1)
save(fig, 'fig_k_sweep')

fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.4))
for ax, setting in zip(axs, ('stand', 'family')):
    g = G.get((setting, True, True, 'main'))
    if not g: continue
    st = (1, 3, 5, 10, 20)
    for m in ('Pooled + fine-tune', 'MAML'):
        mu = [np.mean(table(g, f'{m} steps={s}', 5)[2]) for s in st]; lo = [ci(table(g, f'{m} steps={s}', 5)[2])[1] for s in st]
        ax.errorbar(st, mu, yerr=lo, color=COL[m], marker=MK[m], ms=4, lw=1.5, capsize=2, label=m)
    ax.set_xscale('log'); ax.set_xticks(st); ax.set_xticklabels(st); ax.set_xlabel('gradient steps at adaptation (K=5)')
    ax.set_title(NAME[setting], fontsize=7, loc='left'); ax.grid(axis='y', color='#e4e3df', lw=.6)
axs[0].set_ylabel('AUPRC on unseen faults'); axs[1].legend(frameon=False, fontsize=7)
save(fig, 'fig_steps_sweep')

open(OUT, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
print("\nshards:", {f"{k[0]}/aug={k[1]}/sum={k[2]}/{k[3]}": len(v.get('MAML', {})) for k, v in G.items()})
