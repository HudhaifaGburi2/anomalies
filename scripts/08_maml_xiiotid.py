"""MAML for few-shot detection of NEW attack types on X-IIoTID  --  written to be read.

The idea in one paragraph
-------------------------
A *task* is "detect attack type A against normal traffic". We have 16 such tasks. We hide some
attack types completely (meta-test). On the others (meta-train) we practise the following game
thousands of times:  take K labelled flows of the attack (+ some normal flows)  ->  adapt the
network with a few gradient steps  ->  check how well the ADAPTED network detects other flows of
the same attack. MAML does not train weights that detect attacks; it trains *starting* weights
(theta) from which a few gradient steps on K examples give a good detector.

    inner loop  (per task, fast) : theta' = theta - alpha * grad_theta  Loss_support(theta)
    outer loop  (across tasks)   : theta  = theta - beta  * grad_theta  Loss_query(theta')
                                                                         ^ note: gradient w.r.t.
                                    the ORIGINAL theta, through the inner update (second order).

Usage:  python 08_maml_xiiotid.py <data_root> [--smoke] [--out results/08_maml_xiiotid.json]
"""
import sys, json, time, argparse, warnings
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
warnings.filterwarnings('ignore')

p = argparse.ArgumentParser()
p.add_argument('root'); p.add_argument('--iters', type=int, default=2000); p.add_argument('--seeds', type=int, default=3)
p.add_argument('--folds', type=int, default=4); p.add_argument('--smoke', action='store_true'); p.add_argument('--out', default=None)
args = p.parse_args()
if args.smoke: args.iters, args.seeds, args.folds = 200, 1, 1
torch.set_num_threads(6)

KS = (1, 5, 10)        # number of labelled attack flows in the support set ("K-shot")
NEG_PER_POS = 10       # normal flows are cheap: the support also holds 10*K normal flows
INNER_STEPS = 5        # gradient steps of adaptation
META_BATCH = 4         # tasks per outer update
OUTER_LR = 1e-3        # beta
INNER_LRS = (0.01, 0.05)  # alpha candidates, chosen on meta-validation attacks (0.2 made the inner loop diverge)
DRAWS = 5              # different support sets per (attack, K) at test time
SMALL = {'MitM', 'Fake_notification'}   # 117 and 28 flows: too few to evaluate


# ============================================================================ 1. DATA -> TASKS
def load():
    d = pd.read_csv(f"{args.root}/xiiotid/X-IIoTID dataset.csv", low_memory=False)
    cls = d.class1.values; ts = pd.to_numeric(d.Timestamp, errors='coerce').fillna(0).values
    X = d.drop(columns=['Date', 'Timestamp', 'Scr_IP', 'Des_IP', 'Scr_port', 'Des_port', 'class1', 'class2', 'class3'])  # identifiers, labels
    cat = pd.get_dummies(X[['Protocol', 'Service', 'Conn_state']].astype(str)).astype(np.float32)
    num = X.drop(columns=['Protocol', 'Service', 'Conn_state'])
    for c in num.columns:
        v = pd.to_numeric(num[c], errors='coerce')
        num[c] = v if v.notna().mean() > .5 else num[c].astype(str).str.upper().map({'TRUE': 1, 'FALSE': 0}).astype(float)
    num = np.log1p(num.fillna(0).clip(lower=0)).astype(np.float32)      # heavy-tailed counts/bytes -> log scale
    return np.hstack([num.values, cat.values]), cls, ts

X_all, cls_all, ts_all = load()
rng = np.random.RandomState(0)
ATTACKS = sorted(str(a) for a in np.unique(cls_all) if a != 'Normal' and a not in SMALL)

# Each attack becomes one task: up to 8000 flows, kept in TIME ORDER.
#   'early' = first 20% of the attack's flows  -> where test-time support examples come from
#   'late'  = remaining 80%                    -> the query we are scored on (no burst leakage)
TASK = {}
for a in ATTACKS:
    i = np.where(cls_all == a)[0]; i = rng.choice(i, min(8000, len(i)), replace=False); i = i[np.argsort(ts_all[i])]
    cut = max(20, len(i) // 5); TASK[a] = dict(all=X_all[i], early=X_all[i[:cut]], late=X_all[i[cut:]][:3000])
i = rng.choice(np.where(cls_all == 'Normal')[0], 80000, replace=False)
NORMAL_TRAIN, NORMAL_TEST = X_all[i[:56000]], X_all[i[56000:66000]]     # normal traffic is shared by every task
shuffled = [str(a) for a in rng.permutation(ATTACKS)]; FOLDS = [shuffled[k::4] for k in range(4)]
print(f"{len(ATTACKS)} attack tasks, {X_all.shape[1]} features. Folds of held-out attacks:"); [print("  fold", k, f) for k, f in enumerate(FOLDS)]


# ============================================================================ 2. MODEL (plain tensors, so the maths is visible)
def init_params(n_in, seed, hidden=64):
    g = torch.Generator().manual_seed(seed); params = []
    for a, b in ((n_in, hidden), (hidden, hidden), (hidden, 1)):
        params += [(torch.randn(b, a, generator=g) * (2 / a) ** .5).requires_grad_(), torch.zeros(b, requires_grad=True)]
    return params                                   # [W1, b1, W2, b2, W3, b3]  == theta

def net(params, x):                                 # 2-hidden-layer MLP -> one logit ("how attack-like is this flow")
    h = torch.relu(x @ params[0].T + params[1]); h = torch.relu(h @ params[2].T + params[3])
    return (h @ params[4].T + params[5]).squeeze(-1)

def loss_fn(params, x, y, pos_weight=1.0):
    return F.binary_cross_entropy_with_logits(net(params, x), y, pos_weight=torch.tensor(float(pos_weight)))


# ============================================================================ 3. THE INNER LOOP (adaptation)
def adapt(params, xs, ys, alpha, steps=INNER_STEPS, second_order=False, trace=None):
    """theta -> theta'.  A few plain gradient-descent steps on the support set.
    second_order=True keeps the computation graph (create_graph), so that later we can differentiate
    the query loss with respect to the ORIGINAL theta *through* these update steps. That is MAML.
    With second_order=False this is exactly ordinary fine-tuning."""
    if not second_order: params = [q.detach().requires_grad_() for q in params]
    for s in range(steps):
        loss = loss_fn(params, xs, ys, pos_weight=NEG_PER_POS)          # support has 1 attack per 10 normal -> reweight
        grads = torch.autograd.grad(loss, params, create_graph=second_order)
        params = [q - alpha * g for q, g in zip(params, grads)]         # theta' = theta - alpha * grad
        if trace is not None: trace.append(float(loss))
    return params


# ============================================================================ 4. EPISODES
def scale(x, mu, sd): return torch.from_numpy(np.clip((x - mu) / sd, -8, 8).astype(np.float32))   # clip: rare one-hot columns give huge z-scores

def sample_episode(attack, k, rs, mu, sd, pool='all', n_query=32):
    """One few-shot problem: support = K attack + 10K normal flows, query = fresh flows of the same attack + normal."""
    a = TASK[attack][pool]; ia = rs.choice(len(a), k + n_query, replace=len(a) < k + n_query); inn = rs.choice(len(NORMAL_TRAIN), NEG_PER_POS * k + 2 * n_query, replace=False)
    xs = np.vstack([a[ia[:k]], NORMAL_TRAIN[inn[:NEG_PER_POS * k]]]); ys = np.r_[np.ones(k), np.zeros(NEG_PER_POS * k)]
    xq = np.vstack([a[ia[k:]], NORMAL_TRAIN[inn[NEG_PER_POS * k:]]]); yq = np.r_[np.ones(n_query), np.zeros(2 * n_query)]
    return scale(xs, mu, sd), torch.tensor(ys, dtype=torch.float32), scale(xq, mu, sd), torch.tensor(yq, dtype=torch.float32), (xs, ys)


# ============================================================================ 5. EVALUATION on held-out attack types
def evaluate(attacks, score_fn, mu, sd, draws=DRAWS):
    """AUPRC of 'attack vs normal' on the LATE flows of each attack, support drawn from its EARLY flows."""
    out = {}
    for a in attacks:
        xq = scale(np.vstack([TASK[a]['late'], NORMAL_TEST]), mu, sd); yq = np.r_[np.ones(len(TASK[a]['late'])), np.zeros(len(NORMAL_TEST))]
        for k in KS:
            r = []
            for d in range(draws):
                xs, ys, _, _, raw = sample_episode(a, k, np.random.RandomState(1000 + d), mu, sd, pool='early', n_query=1)
                r.append(average_precision_score(yq, score_fn(xs, ys, xq, raw)))
            out[(a, k)] = float(np.mean(r))
    return out

def neural_scorer(params, alpha, steps=INNER_STEPS):          # alpha=None -> use the network as is (zero-shot)
    def f(xs, ys, xq, raw):
        q = params if alpha is None else adapt(params, xs, ys, alpha, steps)
        with torch.no_grad(): return net(q, xq).numpy()
    return f

def logreg_scorer(xs, ys, xq, raw):                            # simplest few-shot baseline: fit on the support alone
    return LogisticRegression(max_iter=300, class_weight='balanced').fit(xs.numpy(), ys.numpy()).predict_proba(xq.numpy())[:, 1]

mean_over = lambda res, k=None: float(np.mean([v for (a, kk), v in res.items() if k is None or kk == k]))


# ============================================================================ 6. TRAINING
def train(train_attacks, val_attacks, mu, sd, seed, meta, alpha=None, log=False):
    """meta=True  : MAML.   loss = query loss AFTER adapting on the support (second order).
       meta=False : 'pooled' pre-training. Same network, same data, but loss = query+support loss with NO adaptation."""
    theta = init_params(X_all.shape[1], seed); opt = torch.optim.Adam(theta, OUTER_LR); rs = np.random.RandomState(seed)
    best, before, after = (-1, None), [], []
    for it in range(1, args.iters + 1):
        outer_loss = 0.
        for a in rs.choice(train_attacks, META_BATCH, replace=False):               # a batch of TASKS, not of samples
            xs, ys, xq, yq, _ = sample_episode(a, int(rs.choice(KS)), rs, mu, sd)
            if meta:
                theta_prime = adapt(theta, xs, ys, alpha, second_order=True)        # inner loop (graph kept)
                outer_loss = outer_loss + loss_fn(theta_prime, xq, yq)              # judged on the QUERY set
                with torch.no_grad(): before.append(float(loss_fn(theta, xq, yq))); after.append(float(loss_fn(theta_prime, xq, yq)))
            else:
                outer_loss = outer_loss + loss_fn(theta, torch.cat([xs, xq]), torch.cat([ys, yq]))
        opt.zero_grad(); (outer_loss / META_BATCH).backward()                       # d(query loss after adaptation) / d(theta)
        torch.nn.utils.clip_grad_norm_(theta, 10.); opt.step()                      # outer update of the INITIALISATION
        if it % 200 == 0 or it == args.iters:
            snap = [q.detach().clone().requires_grad_() for q in theta]
            v = mean_over(evaluate(val_attacks, neural_scorer(snap, alpha if meta else 0.1), mu, sd, draws=3))   # unseen VALIDATION attacks
            if v > best[0]: best = (v, snap)
            if log and meta: print(f"      iter {it:5d} | query loss BEFORE adapting {np.mean(before[-800:]):.3f} -> AFTER {np.mean(after[-800:]):.3f} | val AUPRC (unseen attacks, adapted) {v:.3f}", flush=True)
    return best


def trace_one_episode(theta, alpha, attack, mu, sd, title):
    """Print what a single adaptation looks like, step by step."""
    xs, ys, xq, yq, _ = sample_episode(attack, 5, np.random.RandomState(7), mu, sd, pool='early', n_query=200)
    tr = []; theta_prime = adapt(theta, xs, ys, alpha, trace=tr)
    with torch.no_grad():
        q0, q1 = float(loss_fn(theta, xq, yq)), float(loss_fn(theta_prime, xq, yq))
        ap0, ap1 = average_precision_score(yq.numpy(), net(theta, xq).numpy()), average_precision_score(yq.numpy(), net(theta_prime, xq).numpy())
        moved = float(sum(((a - b) ** 2).sum() for a, b in zip(theta, theta_prime)) ** .5) / float(sum((a ** 2).sum() for a in theta) ** .5)
    print(f"    [{title}] unseen attack '{attack}', support = {int(ys.sum())} attack + {int((1 - ys).sum())} normal flows, alpha={alpha}")
    print("      support loss at each inner step: " + ' -> '.join(f"{v:.3f}" for v in tr))
    print(f"      query loss {q0:.3f} -> {q1:.3f} | query AUPRC {ap0:.3f} -> {ap1:.3f} | weights moved by {100 * moved:.1f}% of their norm", flush=True)


# ============================================================================ 7. RUN: cross-validation over attack types
t0 = time.time(); RES = {}                       # RES[method][seed][(attack, K)] = AUPRC
METHODS = ['LogReg on support only', 'Pooled, no adaptation', 'Pooled + fine-tune', 'MAML']
for m in METHODS: RES[m] = [dict() for _ in range(args.seeds)]
for f in range(args.folds):
    test = FOLDS[f]; rest = [a for a in shuffled if a not in test]; val, tr_att = rest[:2], rest[2:]
    ref = np.vstack([NORMAL_TRAIN] + [TASK[a]['all'] for a in tr_att]); mu, sd = ref.mean(0), ref.std(0) + 1e-6      # scaler: meta-train data only
    print(f"\n===== fold {f}: meta-train on {len(tr_att)} attacks, validate on {val}, TEST on unseen {test}", flush=True)
    for seed in range(args.seeds):
        show = (f == 0 and seed == 0)
        if show:
            print("  --- what one adaptation looks like BEFORE any meta-training (random theta):")
            trace_one_episode(init_params(X_all.shape[1], seed), INNER_LRS[0], test[0], mu, sd, "untrained")
            print("  --- meta-training (MAML). Watch the gap between BEFORE and AFTER: the init is learning to be adaptable.")
        cands = []
        for alpha in INNER_LRS:
            if show: print(f"    alpha = {alpha}")
            cands.append((alpha,) + train(tr_att, val, mu, sd, seed, meta=True, alpha=alpha, log=show))
        alpha, v_maml, theta = max(cands, key=lambda c: c[1])
        _, pooled = train(tr_att, val, mu, sd, seed, meta=False)
        grid = [(a_, s_, mean_over(evaluate(val, neural_scorer(pooled, a_, s_), mu, sd, draws=3))) for a_ in (0.01, 0.1) for s_ in (5, 20)]
        ft_alpha, ft_steps, v_ft = max(grid, key=lambda c: c[2])                     # fine-tuning gets its own tuning, on the same validation attacks
        if show:
            print("  --- the same episode AFTER training:")
            trace_one_episode(theta, alpha, test[0], mu, sd, "MAML init"); trace_one_episode(pooled, ft_alpha, test[0], mu, sd, "pooled init")
        print(f"  [{time.time() - t0:5.0f}s] seed {seed}: MAML alpha={alpha} (val {v_maml:.3f}) | fine-tune alpha={ft_alpha}, steps={ft_steps} (val {v_ft:.3f})", flush=True)
        for name, fn in (('LogReg on support only', logreg_scorer), ('Pooled, no adaptation', neural_scorer(pooled, None)),
                         ('Pooled + fine-tune', neural_scorer(pooled, ft_alpha, ft_steps)), ('MAML', neural_scorer(theta, alpha))):
            RES[name][seed].update(evaluate(test, fn, mu, sd))

# ============================================================================ 8. REPORT
done = [a for f in range(args.folds) for a in FOLDS[f]]
print(f"\n===== RESULTS: AUPRC on attack types never seen in training ({len(done)} attacks, {args.seeds} seeds, {DRAWS} support draws)")
print(f"{'method':26s}" + ''.join(f"{'K=%d' % k:>16s}" for k in KS))
for m in METHODS:
    print(f"{m:26s}" + ''.join(f"{np.mean([mean_over(r, k) for r in RES[m]]):>9.3f}±{np.std([mean_over(r, k) for r in RES[m]]):.3f} " for k in KS))
print(f"\nper attack at K=5 (mean over seeds):\n{'attack':32s}" + ''.join(f"{m[:22]:>24s}" for m in METHODS))
for a in done: print(f"{a:32s}" + ''.join(f"{np.mean([r[(a, 5)] for r in RES[m]]):>24.3f}" for m in METHODS))
for k in KS:
    d = np.array([np.mean([r[(a, k)] for r in RES['MAML']]) - np.mean([r[(a, k)] for r in RES['Pooled + fine-tune']]) for a in done])
    print(f"K={k}: MAML minus fine-tune per attack: mean {d.mean():+.3f}, MAML better on {(d > 0.01).sum()}/{len(d)}, worse on {(d < -0.01).sum()}/{len(d)}")
if args.out: json.dump({m: [{f"{a}|{k}": v for (a, k), v in r.items()} for r in RES[m]] for m in METHODS}, open(args.out, 'w'), indent=1)
print(f"done in {time.time() - t0:.0f}s")
