"""X-IIoTID: does detecting an unseen attack type need few-shot adaptation?
Usage: python 07_xiiotid_need_check.py <data_root>"""
import sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingClassifier as GBM
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score as auc, average_precision_score as ap
d = pd.read_csv(f"{sys.argv[1]}/xiiotid/X-IIoTID dataset.csv", low_memory=False)
print("shape", d.shape); print(d.class3.value_counts().to_dict()); print(d.class2.value_counts().to_dict()); print(d.class1.value_counts().to_dict())
drop = ['Date', 'Timestamp', 'Scr_IP', 'Des_IP', 'Scr_port', 'Des_port', 'class1', 'class2', 'class3']   # identifiers and labels
X = d.drop(columns=drop).copy()
for c in X.columns:
    if c in ('Protocol', 'Service', 'Conn_state'): X[c] = X[c].astype('category').cat.codes
    else:
        v = pd.to_numeric(X[c], errors='coerce')
        X[c] = v if v.notna().mean() > .5 else X[c].astype(str).str.upper().map({'TRUE': 1, 'FALSE': 0}).astype(float)
X = X.astype(np.float32); print("features", X.shape[1], "| NaN frac", round(float(X.isna().mean().mean()), 4))
y = (d.class3 != 'Normal').astype(int).values; c1 = d.class1.values
rs = np.random.RandomState(0); idx = np.concatenate([rs.choice(np.where(c1 == c)[0], min(8000, (c1 == c).sum()), False) if c != 'Normal' else rs.choice(np.where(c1 == c)[0], 80000, False) for c in np.unique(c1)])
rs.shuffle(idx); X, y, c1 = X.iloc[idx].reset_index(drop=True), y[idx], c1[idx]
te = rs.rand(len(y)) < .3; tr = ~te; attacks = [c for c in np.unique(c1) if c != 'Normal']
print(f"subsample: {len(y)} rows, {len(attacks)} attack types, train {tr.sum()} test {te.sum()}  (random flow split, not time-based)")
gall = GBM(max_iter=100).fit(X[tr], y[tr]); pall = gall.predict_proba(X[te])[:, 1]
Xf = X.fillna(0); sc = StandardScaler().fit(np.log1p(Xf[tr].clip(lower=0)));  Z = lambda A: sc.transform(np.log1p(A.fillna(0).clip(lower=0)))
print("\nAUPRC (held-out attack vs normal on test rows; positives ~ %d each)" % int(te.mean() * 8000))
print(f"{'attack':28s}{'seen':>7s}{'unseen':>8s} | K-shot: support-only LR / pooled+support GBM" + ''.join(f"{'K=%d' % k:>16s}" for k in (1, 5, 10)))
rows = []
for a in attacks[int(sys.argv[2]) if len(sys.argv) > 2 else 0:]:
    m = te & ((c1 == a) | (c1 == 'Normal')); ya = (c1[m] == a).astype(int)
    trm = tr & (c1 != a); g0 = GBM(max_iter=100).fit(X[trm], y[trm]); un = ap(ya, g0.predict_proba(X[m])[:, 1]); se = ap(ya, pall[m[te]])
    cell = []
    for K in (1, 5, 10):
        A_, B_ = [], []
        for s in range(2):
            r2 = np.random.RandomState(s); sp = np.r_[r2.choice(np.where(tr & (c1 == a))[0], K, False), r2.choice(np.where(tr & (c1 == 'Normal'))[0], 10 * K, False)]
            lr = LogisticRegression(max_iter=300, class_weight='balanced').fit(Z(X.iloc[sp]), y[sp]); A_.append(ap(ya, lr.predict_proba(Z(X[m]))[:, 1]))
            sub = r2.choice(np.where(trm)[0], 40000, False); w = np.r_[np.ones(len(sub)), np.full(len(sp), 40000 / len(sp) / 10)]
            g1 = GBM(max_iter=100).fit(pd.concat([X.iloc[sub], X.iloc[sp]]), np.r_[y[sub], y[sp]], sample_weight=w); B_.append(ap(ya, g1.predict_proba(X[m])[:, 1]))
        cell.append((np.mean(A_), np.mean(B_)))
    rows.append((a, se, un, cell)); print(f"{a:28s}{se:7.3f}{un:8.3f} |" + ' ' * 44 + ''.join(f"{x:>8.3f}/{z:.3f}  " for x, z in cell), flush=True)
print(f"\nmean: seen {np.mean([r[1] for r in rows]):.3f} unseen {np.mean([r[2] for r in rows]):.3f} | " + ' '.join(f"K={k}: LR {np.mean([r[3][i][0] for r in rows]):.3f} pooled+support {np.mean([r[3][i][1] for r in rows]):.3f}" for i, k in enumerate((1, 5, 10))))
print("attacks with unseen AUPRC < 0.5:", [r[0] for r in rows if r[2] < .5])
