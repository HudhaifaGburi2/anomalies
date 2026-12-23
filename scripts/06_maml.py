"""One-class MAML vs the 2-sample transferred-std baseline on Anomaly-TCM.

Tasks = products. Meta-train: ds3 + ds4 products (4 ds4 products held out for meta-validation).
Meta-test: ds5 and ds6, reported in three groups (early unseen, late-arriving unseen, seen-with-drift).
Usage: python 06_maml.py <data_root> [--iters N] [--seeds K] [--smoke]
"""
import sys, json, time, argparse, warnings
import numpy as np, pandas as pd, torch, torch.nn.functional as Fn
from sklearn.metrics import average_precision_score as ap
warnings.filterwarnings('ignore')
pa = argparse.ArgumentParser(); pa.add_argument('root'); pa.add_argument('--iters', type=int, default=3000)
pa.add_argument('--seeds', type=int, default=3); pa.add_argument('--smoke', action='store_true'); pa.add_argument('--out', default=None)
A = pa.parse_args()
if A.smoke: A.iters, A.seeds = 200, 1
torch.set_num_threads(6)
NS, DRAWS, QSTART, STEPS, FAMS = (2, 5, 10), 5, 50, 3, ['Reduction', 'Electric', 'Bearing', 'WorkRoll']

# ---------------------------------------------------------------- data
def load(i):
    d = pd.read_csv(f"{A.root}/tcm/tcm5_dataset_{i}.csv"); lab = [c for c in d.columns if c.startswith('Anomaly')]
    d['y'] = (d[lab].sum(axis=1) > 0).astype(int)
    d['prod'] = d[['thickness_entry', 'thickness_exit', 'width', 'ys_entry']].astype(str).agg('|'.join, axis=1)
    fam = pd.Series('normal', index=d.index)
    for f in FAMS: fam[d[[c for c in lab if f in c]].any(axis=1)] = f
    d['fam'] = fam; return d
D = {i: load(i) for i in (3, 4, 5, 6)}
F = [c for c in D[3].columns if not c.startswith('Anomaly') and c not in ('y', 'prod', 'fam') and 'mileage' not in c]
def tasks(i):
    return [dict(name=f"ds{i}:{p}", ds=i, prod=p, X=g[F].values.astype(np.float32), y=g.y.values, fam=g.fam.values, first=int(g.index.min()))
            for p, g in D[i].groupby('prod', sort=True)]
T3, T4, T5, T6 = tasks(3), tasks(4), tasks(5), tasks(6)
vi = set(np.random.RandomState(0).choice(len(T4), 4, replace=False).tolist())
VAL = [t for j, t in enumerate(T4) if j in vi]; TRAIN = T3 + [t for j, t in enumerate(T4) if j not in vi]
seen = {t['prod'] for t in T4}
GROUPS = {'early_unseen(ds5)': [t for t in T5 if t['first'] < 5000],
          'late_unseen(ds5+ds6)': [t for t in T5 + T6 if t['first'] >= 5000],
          'seen_drift(ds6)': [t for t in T6 if t['prod'] in seen]}
# statistics from meta-train normals only
Xn = np.concatenate([t['X'][t['y'] == 0] for t in TRAIN]); MU, SD = Xn.mean(0), Xn.std(0) + 1e-9
WSTD = np.mean([t['X'][t['y'] == 0].std(0) for t in TRAIN], axis=0)
VARF = WSTD > 1e-6 * SD                      # drop product-constant features for support-centred inputs
print(f"features={len(F)} varying={VARF.sum()} | train tasks={len(TRAIN)} val={len(VAL)} | groups:", {k: len(v) for k, v in GROUPS.items()}, flush=True)

def zfeat(X, S):  # baseline z-vector: support mean, spread transferred from meta-train products
    return (X[:, VARF] - S[:, VARF].mean(0)) / WSTD[VARF]
def inp(X, S, mode):
    if mode == 'raw': return torch.from_numpy(np.clip((X - MU) / SD, -10, 10).astype(np.float32))
    z = zfeat(X, S); return torch.from_numpy((np.sign(z) * np.log1p(np.abs(z))).astype(np.float32))
DIN = {'raw': len(F), 'ctx': int(VARF.sum())}

# ---------------------------------------------------------------- model
def init(din, seed, h=64):
    g = torch.Generator().manual_seed(seed); ps = []
    for a, b in ((din, h), (h, h), (h, 1)):
        ps += [(torch.randn(b, a, generator=g) * (2 / a) ** .5).requires_grad_(), torch.zeros(b, requires_grad=True)]
    return ps
def net(ps, x):
    x = torch.relu(x @ ps[0].T + ps[1]); x = torch.relu(x @ ps[2].T + ps[3]); return (x @ ps[4].T + ps[5]).squeeze(-1)
def adapt(ps, xs, lr, steps=STEPS, graph=False):
    """one-class inner loop: support holds (assumed) normal coils only -> push their score down"""
    if not graph: ps = [p.detach().requires_grad_() for p in ps]
    for _ in range(steps):
        gr = torch.autograd.grad(Fn.softplus(net(ps, xs)).mean(), ps, create_graph=graph)
        ps = [p - lr * g for p, g in zip(ps, gr)]
    return ps

def episode(t, rs):
    n = int(rs.choice(NS)); no, an = np.where(t['y'] == 0)[0], np.where(t['y'] == 1)[0]
    s = rs.choice(no, n, replace=False); qn = rs.choice(np.setdiff1d(no, s), 48, replace=False); qa = rs.choice(an, 16, replace=len(an) < 16)
    return t['X'][s], t['X'][np.r_[qn, qa]], torch.cat([torch.zeros(48), torch.ones(16)])

def support(t, n, draw, filtered):
    idx = np.where(t['y'] == 0)[0] if filtered else np.arange(len(t['y']))
    return t['X'][idx[draw * n:(draw + 1) * n]]

@torch.no_grad()
def _score(ps, x): return net(ps, x).numpy()
def evaluate(scorer, ts, filtered, ns=NS, draws=DRAWS):
    """mean AUPRC over products x draws for each N; query = product rows from QSTART on (fixed across N, draws)"""
    out, fam = {}, {}
    for n in ns:
        r, fr = [], {f: [] for f in FAMS}
        for t in ts:
            Xq, yq, fq = t['X'][QSTART:], t['y'][QSTART:], t['fam'][QSTART:]
            for d in range(draws):
                S = support(t, n, d, filtered); sc = scorer(Xq, S); r.append(ap(yq, sc))
                for f in FAMS:
                    m = (fq == 'normal') | (fq == f)
                    if (fq == f).sum() >= 3: fr[f].append(ap((fq[m] == f).astype(int), sc[m]))
        out[n] = float(np.mean(r)); fam[n] = {f: float(np.mean(v)) if v else None for f, v in fr.items()}
    return out, fam
def nn_scorer(ps, mode, lr):  # lr=None -> no adaptation
    def f(Xq, S):
        p = ps if lr is None else [q.detach() for q in adapt(ps, inp(S, S, mode), lr)]
        return _score(p, inp(Xq, S, mode))
    return f
base_scorer = lambda Xq, S: np.abs(zfeat(Xq, S)).max(1)
def oracle_scorer(t):  # product's own mean/std from all its normal rows (upper reference, uses labels)
    n = t['X'][t['y'] == 0]; return np.abs((t['X'][QSTART:, VARF] - n[:, VARF].mean(0)) / (n[:, VARF].std(0) + 1e-9)).max(1)

def train(mode, meta, lr_in, seed, iters):
    ps = init(DIN[mode], seed); opt = torch.optim.Adam(ps, 1e-3); rs = np.random.RandomState(seed); best = (-1, None)
    for it in range(1, iters + 1):
        loss = 0
        for j in rs.choice(len(TRAIN), 8, replace=False):
            S, Q, yq = episode(TRAIN[j], rs)
            p = adapt(ps, inp(S, S, mode), lr_in, graph=True) if meta else ps
            loss = loss + Fn.binary_cross_entropy_with_logits(net(p, inp(Q, S, mode)), yq)
        opt.zero_grad(); (loss / 8).backward(); torch.nn.utils.clip_grad_norm_(ps, 10.); opt.step()
        if it % 200 == 0 or it == iters:  # early stopping on meta-validation products; pooled model is validated as it is trained (no adaptation)
            v = np.mean(list(evaluate(nn_scorer([q.detach() for q in ps], mode, lr_in if meta else None), VAL, True, draws=3)[0].values()))
            if v > best[0]: best = (v, [q.detach().clone().requires_grad_() for q in ps])
    return best

# ---------------------------------------------------------------- run
t0 = time.time(); R = {}
vb = evaluate(base_scorer, VAL, True, draws=3)[0]; print("VAL baseline (transferred-std max-z) AUPRC by N:", {k: round(v, 3) for k, v in vb.items()}, flush=True)
LRS = (0.01, 0.1); MODELS = {}
for mode in ('raw', 'ctx'):
    for seed in range(A.seeds):
        # MAML: inner lr chosen on meta-validation
        cand = [(lr,) + train(mode, True, lr, seed, A.iters) for lr in LRS]; lr, v, ps = max(cand, key=lambda c: c[1])
        MODELS[(f'MAML-{mode}', seed)] = (ps, lr); print(f"[{time.time()-t0:5.0f}s] MAML-{mode} seed{seed}: val by inner-lr {[(c[0], round(c[1], 3)) for c in cand]} -> lr={lr}", flush=True)
        # sanity: adaptation with plenty of normals on a meta-TRAIN product
        if seed == 0:
            sn = evaluate(nn_scorer(ps, mode, lr), TRAIN[:6], True, ns=(50,), draws=1)[0][50]; sb = evaluate(base_scorer, TRAIN[:6], True, ns=(50,), draws=1)[0][50]
            print(f"         sanity N=50 on 6 meta-train products: MAML-{mode} {sn:.3f} vs baseline {sb:.3f}", flush=True)
        # pretrain (no bilevel objective), then the identical inner loop at test time; fine-tune lr chosen on meta-validation
        v0, pp = train(mode, False, None, seed, A.iters)
        fv = [(l, np.mean(list(evaluate(nn_scorer(pp, mode, l), VAL, True, draws=3)[0].values()))) for l in LRS]; fl = max(fv, key=lambda c: c[1])[0]
        MODELS[(f'Pooled-{mode} (no adapt)', seed)] = (pp, None); MODELS[(f'Pooled-{mode} + finetune', seed)] = (pp, fl)
        print(f"[{time.time()-t0:5.0f}s] Pooled-{mode} seed{seed}: val no-adapt {v0:.3f}, finetune {[(a, round(b, 3)) for a, b in fv]} -> lr={fl}", flush=True)

if A.out: torch.save({f'{k[0]}|seed{k[1]}': dict(params=[q.detach() for q in v[0]], inner_lr=v[1]) for k, v in MODELS.items()}, A.out.replace('.json', '_models.pt'))
names = ['MAML-raw', 'Pooled-raw (no adapt)', 'Pooled-raw + finetune', 'MAML-ctx', 'Pooled-ctx (no adapt)', 'Pooled-ctx + finetune']
for g, ts in GROUPS.items():
    for filt in ((True, False) if 'late' in g else (True,)):
        key = f"{g} | support={'first N normal coils' if filt else 'first N coils, unfiltered'}"; R[key] = {}
        b, bf = evaluate(base_scorer, ts, filt); orc = float(np.mean([ap(t['y'][QSTART:], oracle_scorer(t)) for t in ts]))
        R[key]['baseline'] = dict(mean=b, fam=bf); R[key]['oracle'] = orc
        print(f"\n=== {key}  (products={len(ts)}; oracle own-stats max-z = {orc:.3f})\n{'method':28s}" + ''.join(f"{'N=%d' % n:>16s}" for n in NS))
        print(f"{'transferred-std max-z':28s}" + ''.join(f"{b[n]:>16.3f}" for n in NS))
        for nm in names:
            ev = [evaluate(nn_scorer(MODELS[(nm, s)][0], 'raw' if 'raw' in nm else 'ctx', MODELS[(nm, s)][1]), ts, filt) for s in range(A.seeds)]
            m = {n: [e[0][n] for e in ev] for n in NS}
            R[key][nm] = dict(seeds=m, fam={n: {f: float(np.mean([e[1][n][f] for e in ev])) if ev[0][1][n][f] is not None else None for f in FAMS} for n in NS})
            print(f"{nm:28s}" + ''.join(f"{np.mean(m[n]):>9.3f}±{np.std(m[n]):.3f} " for n in NS))
        print("  per-family AUPRC at N=5 (family vs normal, mean over products with >=3 cases):")
        for nm in ['baseline', 'MAML-ctx', 'Pooled-ctx (no adapt)', 'MAML-raw']:
            fm = R[key][nm]['fam'][5]; print(f"   {nm:26s}", {f: (round(v, 3) if v is not None else None) for f, v in fm.items()})
        sys.stdout.flush()
if A.out: json.dump(R, open(A.out, 'w'), indent=1)
print(f"\ndone in {time.time()-t0:.0f}s")
