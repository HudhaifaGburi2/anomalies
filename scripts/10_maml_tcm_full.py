"""Full experiment for the paper: few-shot detection of NEW fault variations / categories on the TCM
steel tandem cold mill, MAML against first-order MAML, Prototypical Networks and non-meta baselines.

Same task design as 09 (read 09 first, it is shorter):
    task      = "detect fault label L against normal coils"   (15 stand-specific labels + Reduction)
    support   = K labelled faulty coils + 10K normal coils
    adaptation= 5 plain gradient steps on the support          ("a few iterations")
    --setting stand  : hide every fault of ONE STAND  -> new VARIATION of a known category
    --setting family : hide a whole CATEGORY          -> new TYPE of fault

What is new compared with 09
    * product statistics come from TRAINING normal coils only (09 also used the test normal coils), and
      model selection uses its own validation normal coils, never the test ones
    * methods: second-order MAML, first-order MAML (FOMAML), Prototypical Networks, pooled training
      (+/- fine-tuning), logistic regression on the support, and the label-free max |z| detector
    * AUROC next to AUPRC, adaptation wall-clock time, K up to 20, and a sweep over the number of
      adaptation steps at test time
    * seeds can be split over several processes (--seed-start / --seeds); results are per seed and per
      fault in the JSON, and 11_analyse.py pools them

Usage: python 10_maml_tcm_full.py <data_root> --setting stand|family [--aug] [--summary]
                                   [--seed-start 0 --seeds 10] [--methods all|core] --out results/x.json
"""
import json, time, argparse, warnings
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
warnings.filterwarnings('ignore')

p = argparse.ArgumentParser()
p.add_argument('root'); p.add_argument('--setting', choices=['stand', 'family'], default='stand')
p.add_argument('--aug', action='store_true', help='stand-permutation augmentation of training episodes')
p.add_argument('--summary', action='store_true', help='append max |z| and mean of top-3 |z| to the inputs')
p.add_argument('--iters', type=int, default=2000); p.add_argument('--seed-start', type=int, default=0); p.add_argument('--seeds', type=int, default=3)
p.add_argument('--methods', choices=['all', 'core'], default='all', help="core = MAML, pooled (+FT), baselines; all adds FOMAML and ProtoNet")
p.add_argument('--sweeps', action='store_true', help='also run the K and inner-step sweeps')
p.add_argument('--folds', type=int, default=None); p.add_argument('--smoke', action='store_true')
p.add_argument('--threads', type=int, default=2); p.add_argument('--out', required=True)
args = p.parse_args()
if args.smoke: args.iters, args.seeds, args.folds = 200, 1, 1
torch.set_num_threads(args.threads)

KS = (1, 5, 10)              # K used during meta-training and in the main table
KS_SWEEP = (1, 2, 5, 10, 20) # K at test time for the sweep
STEPS_SWEEP = (1, 3, 5, 10, 20)
NEG_PER_POS = 10; INNER_STEPS = 5; META_BATCH = 4; OUTER_LR = 1e-3; INNER_LRS = (0.01, 0.05); DRAWS = 5
FAMILIES = ('Electric', 'Bearing', 'WorkRoll')
N_TEST_NORMAL_PER_FILE = 2500


# ============================================================================ 1. DATA -> TASKS
def load():
    """Each coil is expressed relative to ITS OWN PRODUCT: z-score against that product's normal coils, then
    signed log. Normal coils reserved for testing are chosen FIRST and are not used for these statistics."""
    X, lab, test = [], [], []; rs = np.random.RandomState(0)
    for i in (3, 4, 5, 6):
        d = pd.read_csv(f"{args.root}/tcm/tcm5_dataset_{i}.csv"); lc = [c for c in d.columns if c.startswith('Anomaly')]
        feats = [c for c in d.columns if c not in lc and 'mileage' not in c]
        d = d[d[lc].sum(axis=1) <= 1].reset_index(drop=True)            # drop the few coils with two faults at once
        name = np.where(d[lc].sum(axis=1) == 0, 'normal', d[lc].idxmax(axis=1).str.replace('Anomaly_', ''))
        is_test = np.zeros(len(d), bool); is_test[rs.choice(np.where(name == 'normal')[0], N_TEST_NORMAL_PER_FILE, replace=False)] = True
        prod = d[['thickness_entry', 'thickness_exit', 'width', 'ys_entry']].astype(str).agg('|'.join, axis=1)
        for _, idx in d.groupby(prod).groups.items():
            idx = np.asarray(idx); g = d.loc[idx, feats].values.astype(np.float64)
            ref = g[(name[idx] == 'normal') & ~is_test[idx]]              # training normals of this product only
            sd = ref.std(0); z = (g - ref.mean(0)) / np.where(sd > 1e-9, sd, 1.0)
            X.append(np.sign(z) * np.log1p(np.abs(z))); lab.append(name[idx]); test.append(is_test[idx])
    return np.vstack(X).astype(np.float32), np.concatenate(lab), np.concatenate(test), feats

X_all, lab_all, test_all, FEATS = load()
STAND_COLS = [[FEATS.index(f"{g}_{s}") for s in range(1, 6)] for g in ('work_roll_diam', 'reduction', 'roll_speed', 'force', 'torque', 'gap', 'motor_power', 'tension')]
N_RAW = len(FEATS)
def permute_stands(x, perm):
    """Meta-augmentation: relabel the stands, so the network cannot memorise WHERE training faults occur."""
    x = x.copy()
    for cols in STAND_COLS: x[:, cols] = x[:, np.array(cols)[perm]]
    return x
if args.summary:   # order-free inputs: the largest deviation and the mean of the three largest
    a = np.sort(np.abs(X_all), axis=1); X_all = np.hstack([X_all, a[:, -1:], a[:, -3:].mean(1, keepdims=True)]).astype(np.float32)
N_IN = X_all.shape[1]
rng = np.random.RandomState(0)
FAULTS = sorted(l for l in np.unique(lab_all) if l != 'normal')
TASK = {}   # 'early' 30% = support pool at test time, 'late' 70% = query
for a in FAULTS:
    i = rng.permutation(np.where(lab_all == a)[0]); cut = max(25, int(.3 * len(i))); TASK[a] = dict(all=X_all[i], early=X_all[i[:cut]], late=X_all[i[cut:]])
NORMAL_TRAIN = X_all[(lab_all == 'normal') & ~test_all]
_held = rng.permutation(np.where((lab_all == 'normal') & test_all)[0])      # held-out normals: half for model selection, half for the test
NORMAL_VAL, NORMAL_TEST = X_all[_held[:len(_held) // 2]], X_all[_held[len(_held) // 2:]]

if args.setting == 'stand':
    FOLDS = [([f"{f}_{s}" for f in FAMILIES], [f"{f}_{s % 5 + 1}" for f in FAMILIES]) for s in range(1, 6)]
else:
    FOLDS = [([f"{f}_{s}" for s in range(1, 6)], [f"{g}_3" for g in FAMILIES if g != f]) for f in FAMILIES]
if args.folds: FOLDS = FOLDS[:args.folds]
print(f"setting={args.setting} aug={args.aug} summary={args.summary} seeds={args.seed_start}..{args.seed_start + args.seeds - 1}: "
      f"{len(FAULTS)} faults (smallest support pool {min(len(TASK[a]['early']) for a in FAULTS)}), {N_IN} inputs, "
      f"{len(NORMAL_TRAIN)} train / {len(NORMAL_VAL)} validation / {len(NORMAL_TEST)} test normal coils", flush=True)


# ============================================================================ 2. MODEL
def init_params(n_in, seed, hidden=64):
    g = torch.Generator().manual_seed(seed); params = []
    for a, b in ((n_in, hidden), (hidden, hidden), (hidden, 1)):
        params += [(torch.randn(b, a, generator=g) * (2 / a) ** .5).requires_grad_(), torch.zeros(b, requires_grad=True)]
    return params

def embed(params, x):                               # the two hidden layers (ProtoNet uses only this part)
    return torch.relu(torch.relu(x @ params[0].T + params[1]) @ params[2].T + params[3])

def net(params, x):                                 # one logit per coil: "how faulty is this coil"
    return (embed(params, x) @ params[4].T + params[5]).squeeze(-1)

def loss_fn(params, x, y, pos_weight=1.0):
    return F.binary_cross_entropy_with_logits(net(params, x), y, pos_weight=torch.tensor(float(pos_weight)))

def adapt(params, xs, ys, alpha, steps=INNER_STEPS, second_order=False):
    """theta -> theta' : a few gradient steps on the support. second_order keeps the graph (MAML)."""
    if not second_order: params = [q.detach().requires_grad_() for q in params]
    for _ in range(steps):
        grads = torch.autograd.grad(loss_fn(params, xs, ys, pos_weight=NEG_PER_POS), params, create_graph=second_order)
        params = [q - alpha * g for q, g in zip(params, grads)]
    return params

def proto_logits(params, xs, ys, xq):
    """Prototypical Network: distance to the normal prototype minus distance to the fault prototype."""
    es, eq = embed(params, xs), embed(params, xq)
    cf, cn = es[ys == 1].mean(0), es[ys == 0].mean(0)
    return ((eq - cn) ** 2).sum(1) - ((eq - cf) ** 2).sum(1)


# ============================================================================ 3. EPISODES
T = lambda x: torch.from_numpy(np.ascontiguousarray(x))

def sample_episode(fault, k, rs, pool='all', n_query=32, perm=None):
    a = TASK[fault][pool]; ia = rs.choice(len(a), k + n_query, replace=len(a) < k + n_query)
    inn = rs.choice(len(NORMAL_TRAIN), NEG_PER_POS * k + 2 * n_query, replace=False)
    xs = np.vstack([a[ia[:k]], NORMAL_TRAIN[inn[:NEG_PER_POS * k]]]); ys = np.r_[np.ones(k), np.zeros(NEG_PER_POS * k)]
    xq = np.vstack([a[ia[k:]], NORMAL_TRAIN[inn[NEG_PER_POS * k:]]]); yq = np.r_[np.ones(n_query), np.zeros(2 * n_query)]
    if perm is not None: xs, xq = permute_stands(xs, perm), permute_stands(xq, perm)
    return T(xs), torch.tensor(ys, dtype=torch.float32), T(xq), torch.tensor(yq, dtype=torch.float32)

def test_support(fault, k, draw):
    """Support drawn from the fault's EARLY pool without replacement; same draws for every method."""
    rs = np.random.RandomState(1000 + draw); a = TASK[fault]['early']
    ia = rs.choice(len(a), k, replace=False); inn = rs.choice(len(NORMAL_TRAIN), NEG_PER_POS * k, replace=False)
    return T(np.vstack([a[ia], NORMAL_TRAIN[inn]])), torch.tensor(np.r_[np.ones(k), np.zeros(NEG_PER_POS * k)], dtype=torch.float32)


# ============================================================================ 4. SCORERS  (support -> scores for the query)
# Each scorer returns (scores, seconds spent adapting to the support). Scoring the query is not timed.
def neural_scorer(params, alpha, steps=INNER_STEPS):
    def f(xs, ys, xq):
        t = time.perf_counter(); q = params if alpha is None else adapt(params, xs, ys, alpha, steps); dt = time.perf_counter() - t
        with torch.no_grad(): return net(q, xq).numpy(), dt
    return f
def proto_scorer(params):
    def f(xs, ys, xq):
        with torch.no_grad():
            t = time.perf_counter(); es = embed(params, xs); cf, cn = es[ys == 1].mean(0), es[ys == 0].mean(0); dt = time.perf_counter() - t
            eq = embed(params, xq); return (((eq - cn) ** 2).sum(1) - ((eq - cf) ** 2).sum(1)).numpy(), dt
    return f
def logreg_scorer(xs, ys, xq):
    t = time.perf_counter(); m = LogisticRegression(max_iter=300, class_weight='balanced').fit(xs.numpy(), ys.numpy()); dt = time.perf_counter() - t
    return m.predict_proba(xq.numpy())[:, 1], dt
def maxz_scorer(xs, ys, xq):
    return xq[:, :N_RAW].abs().max(1).values.numpy(), 0.0

QUERY = {}
def query(fault, split):
    """Query = the fault's late coils + held-out normal coils ('val' for model selection, 'test' for reporting)."""
    if (fault, split) not in QUERY:
        n = NORMAL_VAL if split == 'val' else NORMAL_TEST
        QUERY[(fault, split)] = (T(np.vstack([TASK[fault]['late'], n])), np.r_[np.ones(len(TASK[fault]['late'])), np.zeros(len(n))])
    return QUERY[(fault, split)]

def evaluate(faults, score_fn, ks=KS, draws=DRAWS, split='test'):
    """{(fault, K): (AUPRC, AUROC, seconds per adaptation)} averaged over support draws."""
    out = {}
    for a in faults:
        xq, yq = query(a, split)
        for k in ks:
            r = []
            for d in range(draws):
                xs, ys = test_support(a, k, d); s, dt = score_fn(xs, ys, xq)
                r.append((average_precision_score(yq, s), roc_auc_score(yq, s), dt))
            out[(a, k)] = tuple(float(v) for v in np.mean(r, 0))
    return out
mean_ap = lambda res: float(np.mean([v[0] for v in res.values()]))


# ============================================================================ 5. TRAINING
def train(train_f, val_f, seed, mode, alpha=None):
    """mode: 'maml' (second order), 'fomaml' (first order), 'proto' (ProtoNet), 'pooled' (no inner loop).
    Model selection every 200 iterations on the validation faults (adapted the way the method is used)."""
    theta = init_params(N_IN, seed); opt = torch.optim.Adam(theta, OUTER_LR); rs = np.random.RandomState(seed); best = (-1, None)
    for it in range(1, args.iters + 1):
        opt.zero_grad()
        for a in rs.choice(train_f, META_BATCH, replace=False):
            xs, ys, xq, yq = sample_episode(a, int(rs.choice(KS)), rs, perm=rs.permutation(5) if args.aug else None)
            if mode == 'maml':
                (loss_fn(adapt(theta, xs, ys, alpha, second_order=True), xq, yq) / META_BATCH).backward()
            elif mode == 'fomaml':     # first order: use the query gradient at theta' as if it were the gradient at theta
                tp = [q.detach().requires_grad_() for q in adapt(theta, xs, ys, alpha)]
                for q, g in zip(theta, torch.autograd.grad(loss_fn(tp, xq, yq), tp)): q.grad = g / META_BATCH if q.grad is None else q.grad + g / META_BATCH
            elif mode == 'proto':
                (F.binary_cross_entropy_with_logits(proto_logits(theta, xs, ys, xq), yq) / META_BATCH).backward()
            else:
                (loss_fn(theta, torch.cat([xs, xq]), torch.cat([ys, yq])) / META_BATCH).backward()
        torch.nn.utils.clip_grad_norm_(theta, 10.); opt.step()
        if it % 200 == 0 or it == args.iters:
            snap = [q.detach().clone().requires_grad_() for q in theta]
            fn = proto_scorer(snap) if mode == 'proto' else neural_scorer(snap, 0.1 if mode == 'pooled' else alpha)
            v = mean_ap(evaluate(val_f, fn, draws=3, split='val'))
            if v > best[0]: best = (v, snap)
    return best


# ============================================================================ 6. RUN
t0 = time.time(); RES = {}     # RES[method][seed]["fault|K"] = [AUPRC, AUROC, sec]
add = lambda m, s, res: RES.setdefault(m, {}).setdefault(str(s), {}).update({f"{a}|{k}": list(v) for (a, k), v in res.items()})
for f, (test, val) in enumerate(FOLDS):
    tr_f = [a for a in FAULTS if a not in test and a not in val]
    print(f"\n===== fold {f}: train {len(tr_f)} faults, validate {val}, TEST {test}", flush=True)
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        models = {}
        for mode in (('maml', 'fomaml') if args.methods == 'all' else ('maml',)):
            cands = [(al,) + train(tr_f, val, seed, mode, al) for al in INNER_LRS]; al, v, th = max(cands, key=lambda c: c[1])
            models[mode] = (th, al); print(f"  [{time.time() - t0:6.0f}s] seed {seed} {mode}: alpha={al} val={v:.3f}", flush=True)
        _, pooled = train(tr_f, val, seed, 'pooled')
        grid = [(a_, s_, mean_ap(evaluate(val, neural_scorer(pooled, a_, s_), draws=3, split='val'))) for a_ in (0.01, 0.1) for s_ in (5, 20)]
        ft_a, ft_s, v_ft = max(grid, key=lambda c: c[2]); print(f"  [{time.time() - t0:6.0f}s] seed {seed} pooled: fine-tune alpha={ft_a} steps={ft_s} val={v_ft:.3f}", flush=True)
        scorers = {'Max |z| (no fault labels)': maxz_scorer, 'LogReg on support': logreg_scorer,
                   'Pooled, no adaptation': neural_scorer(pooled, None), 'Pooled + fine-tune': neural_scorer(pooled, ft_a, ft_s),
                   'MAML': neural_scorer(*models['maml'])}
        if args.methods == 'all':
            v_p, proto = train(tr_f, val, seed, 'proto'); print(f"  [{time.time() - t0:6.0f}s] seed {seed} proto: val={v_p:.3f}", flush=True)
            scorers['FOMAML'] = neural_scorer(*models['fomaml']); scorers['ProtoNet'] = proto_scorer(proto)
        for name, fn in scorers.items(): add(name, seed, evaluate(test, fn, ks=KS_SWEEP if args.sweeps else KS))
        if args.sweeps:     # number of adaptation steps at test time, K=5
            for st in STEPS_SWEEP:
                add(f'MAML steps={st}', seed, evaluate(test, neural_scorer(models['maml'][0], models['maml'][1], st), ks=(5,)))
                add(f'Pooled + fine-tune steps={st}', seed, evaluate(test, neural_scorer(pooled, ft_a, st), ks=(5,)))
        json.dump(dict(args=vars(args), results=RES), open(args.out, 'w'))     # save after every seed

# quick look (11_analyse.py makes the paper tables)
print(f"\n===== {args.setting} aug={args.aug} summary={args.summary}: mean AUPRC over held-out faults and seeds")
for m, by_seed in RES.items():
    if 'steps=' in m: continue
    print(f"{m:28s}" + ''.join(f"  K={k}: {np.mean([v[0] for s in by_seed.values() for key, v in s.items() if key.endswith(f'|{k}')]):.3f}" for k in KS))
print(f"done in {time.time() - t0:.0f}s")
