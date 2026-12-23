"""Revision experiment (reviewer comments 3 and 4): state-of-the-art baselines and threshold metrics.

Reuses sections 1-5 of 10_maml_tcm_full.py VERBATIM (data, product-relative inputs, tasks, fixed support draws,
scorers, training loop), so every number here is computed on exactly the same held-out faults, query sets and
support sets as the paper's Table 1. What this script adds:

  new baselines
    * Isolation Forest   (label-free, fitted on training normal coils)              Liu et al. 2008
    * Deep autoencoder   (label-free, reconstruction error, training normal coils)  the family used on TCM by
                                                                                    Jakubowski et al.
    * DevNet             (deviation network: few labelled anomalies + unlabelled    Pang et al. 2019
                          normal data, trained from scratch per new fault)
    * ANIL               (MAML variant that adapts only the output layer)          Raghu et al. 2020
  new metrics (next to AUPRC and AUROC)
    * F1max      : best F1 over all thresholds of the query scores
    * TPR@1%FPR  : share of faulty coils caught when at most 1% of normal coils raise an alarm
  MAML, Pooled and Pooled + fine-tune are retrained with the same seeds, which both gives them the new metrics
  and checks that Table 1 is reproducible.

Usage:
  python 12_sota_baselines.py data --setting stand|family --seed-start 0 --seeds 2 --out results/runs/sota_x.json
  python 12_sota_baselines.py data --setting stand --label-free-only --seeds 10 --out results/runs/sota_free.json
     (Isolation Forest, autoencoder, DevNet, Max |z| and LogReg do not use the training faults, so they are
      identical in both protocols, which hold out the same 15 faults; they are run once.)
"""
import sys, json, time, argparse
import numpy as np, torch
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, roc_curve

p = argparse.ArgumentParser()
p.add_argument('root'); p.add_argument('--setting', choices=['stand', 'family'], default='stand')
p.add_argument('--seed-start', type=int, default=0); p.add_argument('--seeds', type=int, default=2)
p.add_argument('--label-free-only', action='store_true'); p.add_argument('--threads', type=int, default=2)
p.add_argument('--smoke', action='store_true'); p.add_argument('--out', required=True)
A = p.parse_args()

# ---- 1. load sections 1-5 of script 10 with the paper's settings (--aug --summary) -------------------------
src = open(__file__.replace('12_sota_baselines.py', '10_maml_tcm_full.py')).read()
src = src[:src.index('# ============================================================================ 6. RUN')]
sys.argv = ['10', A.root, '--setting', A.setting, '--aug', '--summary', '--threads', str(A.threads), '--out', '/dev/null'] + (['--smoke'] if A.smoke else [])
exec(compile(src, '10_maml_tcm_full.py', 'exec'))          # defines X_all, TASK, FOLDS, train, adapt, scorers, ...

# ---- 2. extended evaluation: same draws as script 10, two more metrics --------------------------------------
def metrics(y, s):
    pr, rc, _ = precision_recall_curve(y, s); f1 = np.max(2 * pr * rc / np.maximum(pr + rc, 1e-12))
    fpr, tpr, _ = roc_curve(y, s); tpr1 = float(np.max(tpr[fpr <= 0.01]))
    return average_precision_score(y, s), roc_auc_score(y, s), f1, tpr1

def evaluate_x(faults, score_fn, ks=KS, draws=DRAWS):
    out = {}
    for a in faults:
        xq, yq = query(a, 'test')
        for k in ks:
            r = []
            for d in range(draws):
                xs, ys = test_support(a, k, d); s, dt = score_fn(xs, ys, xq); r.append(metrics(yq, s) + (dt,))
            out[f"{a}|{k}"] = [float(v) for v in np.mean(r, 0)]
    return out

# ---- 3. new scorers --------------------------------------------------------------------------------------------
def iforest_scorer(seed):
    m = IsolationForest(n_estimators=200, random_state=seed, n_jobs=A.threads).fit(NORMAL_TRAIN)
    cache = {}
    def f(xs, ys, xq):
        key = xq.data_ptr()
        if key not in cache: cache[key] = -m.score_samples(xq.numpy())
        return cache[key], 0.0
    return f

def autoencoder_scorer(seed, epochs=30):
    """MLP autoencoder 48-32-8-32-48 trained on normal coils; anomaly score = reconstruction error."""
    torch.manual_seed(seed); d = N_IN
    ae = torch.nn.Sequential(torch.nn.Linear(d, 32), torch.nn.ReLU(), torch.nn.Linear(32, 8), torch.nn.ReLU(),
                             torch.nn.Linear(8, 32), torch.nn.ReLU(), torch.nn.Linear(32, d))
    opt = torch.optim.Adam(ae.parameters(), 1e-3); xt = T(NORMAL_TRAIN); g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(xt), generator=g).split(256):
            opt.zero_grad(); ((ae(xt[idx]) - xt[idx]) ** 2).mean().backward(); opt.step()
    ae.eval(); cache = {}
    def f(xs, ys, xq):
        key = xq.data_ptr()
        if key not in cache:
            with torch.no_grad(): cache[key] = ((ae(xq) - xq) ** 2).mean(1).numpy()
        return cache[key], 0.0
    return f

def devnet_scorer(seed, iters=300, margin=5.0, batch=128):
    """DevNet: scores of normal data are pushed towards a N(0,1) reference, labelled anomalies at least `margin`
    standard deviations above it. Trained from scratch on each support set (K labelled faults) together with
    unlabelled training coils treated as normal, as in the original method."""
    def f(xs, ys, xq):
        t = time.perf_counter(); torch.manual_seed(seed); rs = np.random.RandomState(seed)
        params = init_params(N_IN, seed); opt = torch.optim.Adam(params, 1e-3)
        pos = xs[ys == 1]; ref = torch.randn(5000)
        for _ in range(iters):
            xa = pos[torch.from_numpy(rs.randint(0, len(pos), batch // 2))]
            xn = T(NORMAL_TRAIN[rs.randint(0, len(NORMAL_TRAIN), batch // 2)])
            dev = (net(params, torch.cat([xa, xn])) - ref.mean()) / ref.std()
            y = torch.cat([torch.ones(len(xa)), torch.zeros(len(xn))])
            loss = ((1 - y) * dev.abs() + y * torch.clamp(margin - dev, min=0)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        dt = time.perf_counter() - t
        with torch.no_grad(): return net(params, xq).numpy(), dt
    return f

# ANIL: the inner loop adapts only the output layer (params[4:6]); the hidden layers are reused unchanged.
def adapt_anil(params, xs, ys, alpha, steps=INNER_STEPS, second_order=False):
    if not second_order: params = [q.detach().requires_grad_() for q in params]
    body, head = params[:4], params[4:]
    with torch.set_grad_enabled(True):
        e = embed(body + head, xs)
        for _ in range(steps):
            l = F.binary_cross_entropy_with_logits((e @ head[0].T + head[1]).squeeze(-1), ys, pos_weight=torch.tensor(float(NEG_PER_POS)))
            gr = torch.autograd.grad(l, head, create_graph=second_order); head = [q - alpha * g_ for q, g_ in zip(head, gr)]
    return body + head

def train_anil(train_f, val_f, seed, alpha):
    theta = init_params(N_IN, seed); opt = torch.optim.Adam(theta, OUTER_LR); rs = np.random.RandomState(seed); best = (-1, None)
    for it in range(1, args.iters + 1):
        opt.zero_grad()
        for a in rs.choice(train_f, META_BATCH, replace=False):
            xs, ys, xq, yq = sample_episode(a, int(rs.choice(KS)), rs, perm=rs.permutation(5))
            (loss_fn(adapt_anil(theta, xs, ys, alpha, second_order=True), xq, yq) / META_BATCH).backward()
        torch.nn.utils.clip_grad_norm_(theta, 10.); opt.step()
        if it % 200 == 0 or it == args.iters:
            snap = [q.detach().clone().requires_grad_() for q in theta]
            v = mean_ap(evaluate(val_f, anil_scorer(snap, alpha), draws=3, split='val'))
            if v > best[0]: best = (v, snap)
    return best

def anil_scorer(params, alpha, steps=INNER_STEPS):
    def f(xs, ys, xq):
        t = time.perf_counter(); q = adapt_anil(params, xs, ys, alpha, steps); dt = time.perf_counter() - t
        with torch.no_grad(): return net(q, xq).numpy(), dt
    return f
ANIL_LRS = (0.05, 0.5)   # the head-only inner loop needs larger steps; chosen on the validation faults

# ---- 4. run ------------------------------------------------------------------------------------------------------
t0 = time.time(); RES = {}
put = lambda m, s, r: RES.setdefault(m, {}).setdefault(str(s), {}).update(r)
seeds = range(A.seed_start, A.seed_start + A.seeds)
if A.label_free_only:
    test_faults = sorted({a for test, _ in FOLDS for a in test})            # the same 15 faults in both protocols
    print(f"label-free / per-task baselines on {len(test_faults)} faults", flush=True)
    put('Max |z| (no fault labels)', 0, evaluate_x(test_faults, maxz_scorer)); put('LogReg on support', 0, evaluate_x(test_faults, logreg_scorer))
    for s in seeds:
        put('Isolation Forest', s, evaluate_x(test_faults, iforest_scorer(s))); print(f"[{time.time()-t0:5.0f}s] seed {s} iforest", flush=True)
        put('Autoencoder', s, evaluate_x(test_faults, autoencoder_scorer(s))); print(f"[{time.time()-t0:5.0f}s] seed {s} AE", flush=True)
        put('DevNet', s, evaluate_x(test_faults, devnet_scorer(s))); print(f"[{time.time()-t0:5.0f}s] seed {s} devnet", flush=True)
        json.dump(dict(args=vars(A), results=RES), open(A.out, 'w'))
else:
    for f_, (test, val) in enumerate(FOLDS):
        tr_f = [a for a in FAULTS if a not in test and a not in val]
        print(f"\n===== fold {f_}: TEST {test}", flush=True)
        for s in seeds:
            c = [(al,) + train(tr_f, val, s, 'maml', al) for al in INNER_LRS]; al_m, v_m, th_m = max(c, key=lambda c: c[1])
            c = [(al,) + train_anil(tr_f, val, s, al) for al in ANIL_LRS]; al_a, v_a, th_a = max(c, key=lambda c: c[1])
            _, pooled = train(tr_f, val, s, 'pooled')
            grid = [(a_, s_, mean_ap(evaluate(val, neural_scorer(pooled, a_, s_), draws=3, split='val'))) for a_ in (0.01, 0.1) for s_ in (5, 20)]
            ft_a, ft_s, _ = max(grid, key=lambda c: c[2])
            print(f"  [{time.time()-t0:6.0f}s] seed {s}: MAML a={al_m} val={v_m:.3f} | ANIL a={al_a} val={v_a:.3f} | FT a={ft_a} steps={ft_s}", flush=True)
            for name, fn in {'MAML': neural_scorer(th_m, al_m), 'ANIL': anil_scorer(th_a, al_a), 'Pooled, no adaptation': neural_scorer(pooled, None),
                             'Pooled + fine-tune': neural_scorer(pooled, ft_a, ft_s)}.items():
                put(name, s, evaluate_x(test, fn))
            json.dump(dict(args=vars(A), results=RES), open(A.out, 'w'))

print(f"\nmean over faults and seeds  [AUPRC AUROC F1max TPR@1%FPR]")
for m, bs in RES.items():
    print(f"{m:26s}" + ''.join(f"  K={k}: " + ' '.join(f"{np.mean([v[i] for d in bs.values() for key, v in d.items() if key.endswith(f'|{k}')]):.3f}" for i in range(4)) for k in KS))
print(f"done in {time.time()-t0:.0f}s")
