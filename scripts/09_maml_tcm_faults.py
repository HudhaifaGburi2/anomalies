"""MAML for few-shot detection of NEW fault variations on the TCM steel tandem cold mill  --  written to be read.

The idea in one paragraph
-------------------------
The mill has four fault categories: Reduction, Electric, Bearing, WorkRoll. The last three occur at
each of the 5 stands, so there are 16 fault labels. A *task* is "detect fault label L against normal
coils". We hide some fault labels completely (meta-test) and practise on the others (meta-train):
take K labelled coils of the fault (+ some normal coils) -> adapt the network with a few gradient
steps -> check how well the ADAPTED network detects other coils with the same fault.

    inner loop  (per task, fast) : theta' = theta - alpha * grad_theta  Loss_support(theta)
    outer loop  (across tasks)   : theta  = theta - beta  * grad_theta  Loss_query(theta')

Two ways of hiding faults:
    --setting stand  : hide every fault of ONE STAND (Electric_s, Bearing_s, WorkRoll_s). All four
                       categories are still seen in training; the test fault is a new VARIATION.
    --setting family : hide a whole CATEGORY (e.g. all Electric faults). Harder: a new kind of fault.

Usage:  python 09_maml_tcm_faults.py <data_root> --setting stand|family [--smoke] [--out results/x.json]
"""
import sys, json, time, argparse, warnings
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
warnings.filterwarnings('ignore')

p = argparse.ArgumentParser()
p.add_argument('root'); p.add_argument('--setting', choices=['stand', 'family'], default='stand')
p.add_argument('--iters', type=int, default=2000); p.add_argument('--seeds', type=int, default=3)
p.add_argument('--folds', type=int, default=None); p.add_argument('--smoke', action='store_true'); p.add_argument('--out', default=None)
p.add_argument('--threads', type=int, default=3)
p.add_argument('--aug', action='store_true', help='stand-permutation augmentation of training episodes')
p.add_argument('--summary', action='store_true', help='append order-free deviation summaries (max |z|, mean of top-3 |z|) to the inputs')
args = p.parse_args()
if args.smoke: args.iters, args.seeds, args.folds = 200, 1, 1
torch.set_num_threads(args.threads)

KS = (1, 5, 10)        # number of labelled faulty coils in the support set ("K-shot")
NEG_PER_POS = 10       # normal coils are cheap: the support also holds 10*K normal coils
INNER_STEPS = 5        # gradient steps of adaptation ("a few iterations")
META_BATCH = 4         # tasks per outer update
OUTER_LR = 1e-3        # beta
INNER_LRS = (0.01, 0.05)  # alpha candidates, chosen on meta-validation faults
DRAWS = 5              # different support sets per (fault, K) at test time
FAMILIES = ('Electric', 'Bearing', 'WorkRoll')


# ============================================================================ 1. DATA -> TASKS
def load():
    """All four multi-fault files. Every coil is expressed RELATIVE TO ITS OWN PRODUCT: z-score against that
    product's normal coils, then signed log. The product is known and has plenty of normal history, so this
    is fair; what is new at test time is the FAULT, not the product."""
    X, lab = [], []
    for i in (3, 4, 5, 6):
        d = pd.read_csv(f"{args.root}/tcm/tcm5_dataset_{i}.csv"); lc = [c for c in d.columns if c.startswith('Anomaly')]
        feats = [c for c in d.columns if c not in lc and 'mileage' not in c]
        d = d[d[lc].sum(axis=1) <= 1]                                   # drop the few coils with two faults at once
        prod = d[['thickness_entry', 'thickness_exit', 'width', 'ys_entry']].astype(str).agg('|'.join, axis=1)
        name = np.where(d[lc].sum(axis=1) == 0, 'normal', d[lc].idxmax(axis=1).str.replace('Anomaly_', ''))
        for _, idx in d.groupby(prod).groups.items():
            g = d.loc[idx, feats].values.astype(np.float64); n = g[name[d.index.get_indexer(idx)] == 'normal']
            sd = n.std(0); z = (g - n.mean(0)) / np.where(sd > 1e-9, sd, 1.0)          # product-constant features -> 0
            X.append(np.sign(z) * np.log1p(np.abs(z))); lab.append(name[d.index.get_indexer(idx)])
    return np.vstack(X).astype(np.float32), np.concatenate(lab), feats

X_all, lab_all, FEATS = load()
# Per-stand measurements sit in fixed columns (force_1 .. force_5 etc). STAND_COLS[g] = the 5 columns of group g.
STAND_COLS = [[FEATS.index(f"{g}_{s}") for s in range(1, 6)] for g in ('work_roll_diam', 'reduction', 'roll_speed', 'force', 'torque', 'gap', 'motor_power', 'tension')]
def permute_stands(x, perm):
    """Meta-augmentation: relabel the stands, so 'a fault at stand 3' becomes 'a fault at stand perm[3]'.
    The network can then not memorise WHERE the training faults live; it has to read that from the support set."""
    x = x.copy()
    for cols in STAND_COLS: x[:, cols] = x[:, np.array(cols)[perm]]
    return x
if args.summary:   # two inputs that do not depend on which sensor deviates: the largest deviation and the mean of the three largest
    a = np.sort(np.abs(X_all), axis=1); X_all = np.hstack([X_all, a[:, -1:], a[:, -3:].mean(1, keepdims=True)]).astype(np.float32)
N_IN = X_all.shape[1]
rng = np.random.RandomState(0)
FAULTS = sorted(l for l in np.unique(lab_all) if l != 'normal')

# Each fault label becomes one task.
#   'early' = a random 30% of its coils  -> where test-time support examples come from
#   'late'  = the other 70%              -> the query we are scored on (never used as support)
TASK = {}
for a in FAULTS:
    i = rng.permutation(np.where(lab_all == a)[0]); cut = max(12, int(.3 * len(i))); TASK[a] = dict(all=X_all[i], early=X_all[i[:cut]], late=X_all[i[cut:]])
i = rng.permutation(np.where(lab_all == 'normal')[0])
NORMAL_TRAIN, NORMAL_TEST = X_all[i[:-10000]], X_all[i[-10000:]]         # normal coils are shared by every task

if args.setting == 'stand':    # test = the three faults of stand s, validate on the three faults of the next stand
    FOLDS = [([f"{f}_{s}" for f in FAMILIES], [f"{f}_{s % 5 + 1}" for f in FAMILIES]) for s in range(1, 6)]
else:                          # test = one whole category, validate on stand 3 of the two remaining ones
    FOLDS = [([f"{f}_{s}" for s in range(1, 6)], [f"{g}_3" for g in FAMILIES if g != f]) for f in FAMILIES]
if args.folds: FOLDS = FOLDS[:args.folds]
print(f"setting={args.setting} aug={args.aug} summary={args.summary}: {len(FAULTS)} fault tasks ({', '.join(f'{a}:{len(TASK[a]['all'])}' for a in FAULTS)}), {N_IN} features, {len(NORMAL_TRAIN)} train / {len(NORMAL_TEST)} test normal coils", flush=True)


# ============================================================================ 2. MODEL (plain tensors, so the maths is visible)
def init_params(n_in, seed, hidden=64):
    g = torch.Generator().manual_seed(seed); params = []
    for a, b in ((n_in, hidden), (hidden, hidden), (hidden, 1)):
        params += [(torch.randn(b, a, generator=g) * (2 / a) ** .5).requires_grad_(), torch.zeros(b, requires_grad=True)]
    return params                                   # [W1, b1, W2, b2, W3, b3]  == theta

def net(params, x):                                 # 2-hidden-layer MLP -> one logit ("how faulty is this coil")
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
        loss = loss_fn(params, xs, ys, pos_weight=NEG_PER_POS)          # support has 1 fault per 10 normal -> reweight
        grads = torch.autograd.grad(loss, params, create_graph=second_order)
        params = [q - alpha * g for q, g in zip(params, grads)]         # theta' = theta - alpha * grad
        if trace is not None: trace.append(float(loss))
    return params


# ============================================================================ 4. EPISODES
def scale(x, mu=None, sd=None): return torch.from_numpy(x)      # inputs are already product-relative z-scores (see load)

def sample_episode(attack, k, rs, mu, sd, pool='all', n_query=32, perm=None):
    """One few-shot problem: support = K faulty + 10K normal coils, query = fresh coils with the same fault + normal."""
    a = TASK[attack][pool]; ia = rs.choice(len(a), k + n_query, replace=len(a) < k + n_query); inn = rs.choice(len(NORMAL_TRAIN), NEG_PER_POS * k + 2 * n_query, replace=False)
    xs = np.vstack([a[ia[:k]], NORMAL_TRAIN[inn[:NEG_PER_POS * k]]]); ys = np.r_[np.ones(k), np.zeros(NEG_PER_POS * k)]
    xq = np.vstack([a[ia[k:]], NORMAL_TRAIN[inn[NEG_PER_POS * k:]]]); yq = np.r_[np.ones(n_query), np.zeros(2 * n_query)]
    if perm is not None: xs, xq = permute_stands(xs, perm), permute_stands(xq, perm)
    return scale(xs, mu, sd), torch.tensor(ys, dtype=torch.float32), scale(xq, mu, sd), torch.tensor(yq, dtype=torch.float32), (xs, ys)


# ============================================================================ 5. EVALUATION on held-out attack types
def evaluate(attacks, score_fn, mu, sd, draws=DRAWS):
    """AUPRC of 'fault vs normal' on the held-back coils of each fault, support drawn from its support pool."""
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

def maxz_scorer(xs, ys, xq, raw):                              # no fault labels at all: largest deviation from the product's normal
    return xq[:, :len(FEATS)].abs().max(1).values.numpy()

mean_over = lambda res, k=None: float(np.mean([v for (a, kk), v in res.items() if k is None or kk == k]))


# ============================================================================ 6. TRAINING
def train(train_attacks, val_attacks, mu, sd, seed, meta, alpha=None, log=False):
    """meta=True  : MAML.   loss = query loss AFTER adapting on the support (second order).
       meta=False : 'pooled' pre-training. Same network, same data, but loss = query+support loss with NO adaptation."""
    theta = init_params(N_IN, seed); opt = torch.optim.Adam(theta, OUTER_LR); rs = np.random.RandomState(seed)
    best, before, after = (-1, None), [], []
    for it in range(1, args.iters + 1):
        outer_loss = 0.
        for a in rs.choice(train_attacks, META_BATCH, replace=False):               # a batch of TASKS, not of samples
            xs, ys, xq, yq, _ = sample_episode(a, int(rs.choice(KS)), rs, mu, sd, perm=rs.permutation(5) if args.aug else None)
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
            v = mean_over(evaluate(val_attacks, neural_scorer(snap, alpha if meta else 0.1), mu, sd, draws=3))   # unseen VALIDATION faults
            if v > best[0]: best = (v, snap)
            if log and meta: print(f"      iter {it:5d} | query loss BEFORE adapting {np.mean(before[-800:]):.3f} -> AFTER {np.mean(after[-800:]):.3f} | val AUPRC (unseen faults, adapted) {v:.3f}", flush=True)
    return best


def trace_one_episode(theta, alpha, attack, mu, sd, title):
    """Print what a single adaptation looks like, step by step."""
    xs, ys, xq, yq, _ = sample_episode(attack, 5, np.random.RandomState(7), mu, sd, pool='early', n_query=200)
    tr = []; theta_prime = adapt(theta, xs, ys, alpha, trace=tr)
    with torch.no_grad():
        q0, q1 = float(loss_fn(theta, xq, yq)), float(loss_fn(theta_prime, xq, yq))
        ap0, ap1 = average_precision_score(yq.numpy(), net(theta, xq).numpy()), average_precision_score(yq.numpy(), net(theta_prime, xq).numpy())
        moved = float(sum(((a - b) ** 2).sum() for a, b in zip(theta, theta_prime)) ** .5) / float(sum((a ** 2).sum() for a in theta) ** .5)
    print(f"    [{title}] unseen fault '{attack}', support = {int(ys.sum())} faulty + {int((1 - ys).sum())} normal coils, alpha={alpha}")
    print("      support loss at each inner step: " + ' -> '.join(f"{v:.3f}" for v in tr))
    print(f"      query loss {q0:.3f} -> {q1:.3f} | query AUPRC {ap0:.3f} -> {ap1:.3f} | weights moved by {100 * moved:.1f}% of their norm", flush=True)


# ============================================================================ 7. RUN: cross-validation over fault labels
t0 = time.time(); RES = {}                       # RES[method][seed][(fault, K)] = AUPRC
METHODS = ['Max |z| (no fault labels)', 'LogReg on support only', 'Pooled, no adaptation', 'Pooled + fine-tune', 'MAML']
for m in METHODS: RES[m] = [dict() for _ in range(args.seeds)]
mu = sd = None
for f, (test, val) in enumerate(FOLDS):
    tr_att = [a for a in FAULTS if a not in test and a not in val]
    print(f"\n===== fold {f}: meta-train on {len(tr_att)} faults {tr_att}, validate on {val}, TEST on unseen {test}", flush=True)
    for seed in range(args.seeds):
        show = (f == 0 and seed == 0)
        if show:
            print("  --- what one adaptation looks like BEFORE any meta-training (random theta):")
            trace_one_episode(init_params(N_IN, seed), INNER_LRS[0], test[0], mu, sd, "untrained")
            print("  --- meta-training (MAML). Watch the gap between BEFORE and AFTER: the init is learning to be adaptable.")
        cands = []
        for alpha in INNER_LRS:
            if show: print(f"    alpha = {alpha}")
            cands.append((alpha,) + train(tr_att, val, mu, sd, seed, meta=True, alpha=alpha, log=show))
        alpha, v_maml, theta = max(cands, key=lambda c: c[1])
        _, pooled = train(tr_att, val, mu, sd, seed, meta=False)
        grid = [(a_, s_, mean_over(evaluate(val, neural_scorer(pooled, a_, s_), mu, sd, draws=3))) for a_ in (0.01, 0.1) for s_ in (5, 20)]
        ft_alpha, ft_steps, v_ft = max(grid, key=lambda c: c[2])                     # fine-tuning gets its own tuning, on the same validation faults
        if show:
            print("  --- the same episode AFTER training:")
            trace_one_episode(theta, alpha, test[0], mu, sd, "MAML init"); trace_one_episode(pooled, ft_alpha, test[0], mu, sd, "pooled init")
        print(f"  [{time.time() - t0:5.0f}s] seed {seed}: MAML alpha={alpha} (val {v_maml:.3f}) | fine-tune alpha={ft_alpha}, steps={ft_steps} (val {v_ft:.3f})", flush=True)
        for name, fn in (('Max |z| (no fault labels)', maxz_scorer), ('LogReg on support only', logreg_scorer), ('Pooled, no adaptation', neural_scorer(pooled, None)),
                         ('Pooled + fine-tune', neural_scorer(pooled, ft_alpha, ft_steps)), ('MAML', neural_scorer(theta, alpha))):
            RES[name][seed].update(evaluate(test, fn, mu, sd))

# ============================================================================ 8. REPORT
done = [a for test, _ in FOLDS for a in test]
print(f"\n===== RESULTS ({args.setting} held out): AUPRC on fault labels never seen in training ({len(done)} faults, {args.seeds} seeds, {DRAWS} support draws)")
print(f"{'method':28s}" + ''.join(f"{'K=%d' % k:>16s}" for k in KS))
for m in METHODS:
    print(f"{m:28s}" + ''.join(f"{np.mean([mean_over(r, k) for r in RES[m]]):>9.3f}±{np.std([mean_over(r, k) for r in RES[m]]):.3f} " for k in KS))
for kk in (1, 5):
    print(f"\nper fault at K={kk} (mean over seeds):\n{'fault':14s}" + ''.join(f"{m[:24]:>26s}" for m in METHODS))
    for a in done: print(f"{a:14s}" + ''.join(f"{np.mean([r[(a, kk)] for r in RES[m]]):>26.3f}" for m in METHODS))
for k in KS:
    d = np.array([np.mean([r[(a, k)] for r in RES['MAML']]) - np.mean([r[(a, k)] for r in RES['Pooled + fine-tune']]) for a in done])
    print(f"K={k}: MAML minus fine-tune per fault: mean {d.mean():+.3f}, MAML better on {(d > 0.01).sum()}/{len(d)}, worse on {(d < -0.01).sum()}/{len(d)}")
if args.out: json.dump({m: [{f"{a}|{k}": v for (a, k), v in r.items()} for r in RES[m]] for m in METHODS}, open(args.out, 'w'), indent=1)
print(f"done in {time.time() - t0:.0f}s")
