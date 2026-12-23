import sys, warnings, pandas as pd, numpy as np
warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor as GBR
from sklearn.metrics import roc_auc_score as auc, average_precision_score as ap
root=sys.argv[1]; D={}
for i in (4,5,6):
    d=pd.read_csv(f"{root}/tcm/tcm5_dataset_{i}.csv"); lab=[c for c in d.columns if c.startswith('Anomaly')]
    d['y']=(d[lab].sum(axis=1)>0).astype(int); d['prod']=d[['thickness_entry','thickness_exit','width','ys_entry']].astype(str).agg('|'.join,axis=1); D[i]=d
F=[c for c in D[4].columns if not c.startswith('Anomaly') and c not in('y','prod') and 'mileage' not in c]
print("A) cold-start one-class per product: support = first N NORMAL rows of the product, query = rest. score=max|z|. mean AUPRC/AUROC over products")
for i in (4,6):
    d=D[i]; gstd=d.loc[d.y==0,F].std()
    for N in (2,5,10,20,50,200):
        r=[];r2=[]
        for p,g in d.groupby('prod'):
            s=g[g.y==0].iloc[:N]; q=g.drop(index=s.index)
            z1=((q[F]-s[F].mean())/ (s[F].std()+1e-9)).abs().max(axis=1) if N>=5 else None
            # shrunk std: within-product pooled std estimated from OTHER products (meta-knowledge)
            oth=d[(d['prod']!=p)&(d.y==0)]; wstd=oth.groupby('prod')[F].std().mean()
            z2=((q[F]-s[F].mean())/(wstd+1e-9)).abs().max(axis=1)
            r.append((ap(q.y,z1),auc(q.y,z1)) if N>=5 else (np.nan,np.nan)); r2.append((ap(q.y,z2),auc(q.y,z2)))
        r=np.array(r);r2=np.array(r2)
        print(f" ds{i} N={N:3d}: own-std maxZ AUPRC {r[:,0].mean():.3f} AUROC {r[:,1].mean():.3f} | transferred-std maxZ AUPRC {r2[:,0].mean():.3f} AUROC {r2[:,1].mean():.3f}")
print("B) drift check: ds5/ds6 per-product maxZ with support = first 200 normals, AUPRC on query split in time thirds")
for i in (5,6):
    d=D[i]; out=[]
    for p,g in d.groupby('prod'):
        s=g[g.y==0].iloc[:200]; q=g.drop(index=s.index)
        if len(q)<150: continue
        z=((q[F]-s[F].mean())/(s[F].std()+1e-9)).abs().max(axis=1)
        out.append([ap(c.y,z.loc[c.index]) if c.y.sum()>0 else np.nan for c in np.array_split(q,3)])
    print(f" ds{i}: early/mid/late AUPRC",np.nanmean(out,axis=0).round(3))
print("C) zero-shot surrogate: GBR predicts each output from inputs, trained on normals of OTHER products; score=max standardized residual. leave-products-out 5 folds")
inp=[c for c in D[6].columns if c.split('_')[0] in('thickness','width','ys','work','reduction','tension','roll') and not c.startswith('Anomaly')]
outc=[c for c in D[6].columns if c.startswith(('force','torque','gap','motor_power'))]
for i in (4,6):
    d=D[i]; ps=np.array(sorted(d['prod'].unique())); np.random.RandomState(0).shuffle(ps); r=[]
    for f in np.array_split(ps,5):
        te=d[d['prod'].isin(f)]; tr=d[(~d['prod'].isin(f))&(d.y==0)]; Z=[]
        for c in outc:
            m=GBR(max_iter=100).fit(tr[inp],tr[c]); rs=tr[c]-m.predict(tr[inp]); Z.append(np.abs(te[c]-m.predict(te[inp]))/(rs.std()+1e-9))
        z=np.max(Z,axis=0); r.append((ap(te.y,z),auc(te.y,z)))
    r=np.array(r); print(f" ds{i}: mean AUPRC {r[:,0].mean():.3f} AUROC {r[:,1].mean():.3f}  folds AUPRC {r[:,0].round(3)}")
