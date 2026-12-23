import sys, pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as ap
root=sys.argv[1]; D={}; P={}
for i in range(1,7):
    d=pd.read_csv(f"{root}/tcm/tcm5_dataset_{i}.csv"); lab=[c for c in d.columns if c.startswith('Anomaly')]
    d['y']=(d[lab].sum(axis=1)>0).astype(int); d['prod']=d[['thickness_entry','thickness_exit','width','ys_entry']].astype(str).agg('|'.join,axis=1); D[i]=d; P[i]=set(d['prod'])
print("product overlap matrix (|Pi & Pj|):"); print(pd.DataFrame([[len(P[i]&P[j]) for j in P] for i in P],index=P,columns=P))
print("unique products overall:",len(set().union(*P.values())))
for i in (4,5,6):
    d=D[i]; fa=d.groupby('prod').apply(lambda g:(g.index.min(),g.index.max(),len(g)))
    print(f"ds{i} product first/last row, n (sorted by first):",sorted(fa.tolist())[:30])
F=[c for c in D[4].columns if not c.startswith('Anomaly') and c not in('y','prod') and 'mileage' not in c]
for i in (5,6):
    d=D[i]; h=len(d)//2
    sh=((d.iloc[h:].groupby('prod')[F].mean()-d.iloc[:h].groupby('prod')[F].mean())/d[d.y==0].groupby('prod')[F].std()).abs()
    print(f"ds{i} within-product mean shift 1st->2nd half in within-product std units, top features:",sh.mean().sort_values(ascending=False).head(6).round(2).to_dict())
print("unfiltered support (first N coils incl. anomalies), transferred-std maxZ AUPRC")
for i in (4,6):
    d=D[i]
    for N in (5,10):
        r=[]
        for p,g in d.groupby('prod'):
            s=g.iloc[:N]; q=g.iloc[N:]; wstd=d[(d['prod']!=p)&(d.y==0)].groupby('prod')[F].std().mean()
            r.append(ap(q.y,((q[F]-s[F].mean())/(wstd+1e-9)).abs().max(axis=1)))
        print(f" ds{i} N={N}: mean {np.mean(r):.3f}  median-centred:",end=' ')
        r=[]
        for p,g in d.groupby('prod'):
            s=g.iloc[:N]; q=g.iloc[N:]; wstd=d[(d['prod']!=p)&(d.y==0)].groupby('prod')[F].std().mean()
            r.append(ap(q.y,((q[F]-s[F].median())/(wstd+1e-9)).abs().max(axis=1)))
        print(f"{np.mean(r):.3f}")
