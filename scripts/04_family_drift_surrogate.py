import sys, warnings, pandas as pd, numpy as np
warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor as GBR
from sklearn.metrics import roc_auc_score as auc, average_precision_score as ap
root=sys.argv[1]; D={}
for i in (4,5,6):
    d=pd.read_csv(f"{root}/tcm/tcm5_dataset_{i}.csv"); lab=[c for c in d.columns if c.startswith('Anomaly')]
    d['y']=(d[lab].sum(axis=1)>0).astype(int); d['prod']=d[['thickness_entry','thickness_exit','width','ys_entry']].astype(str).agg('|'.join,axis=1)
    fam=pd.Series('normal',index=d.index)
    for f in ['Reduction','Electric','Bearing','WorkRoll']: fam[d[[c for c in lab if f in c]].any(axis=1)]=f
    d['fam']=fam; D[i]=d
F=[c for c in D[4].columns if not c.startswith('Anomaly') and c not in('y','prod','fam') and 'mileage' not in c]
print("A2) per-family AUPRC (family vs normal), pooled over products; N=5 normals transferred-std maxZ vs N=200 own-std")
for i in (4,6):
    d=D[i]; Z5=pd.Series(np.nan,index=d.index); Z200=Z5.copy()
    for p,g in d.groupby('prod'):
        nn=g[g.y==0]; oth=d[(d['prod']!=p)&(d.y==0)]; wstd=oth.groupby('prod')[F].std().mean()
        q=g.drop(index=nn.index[:5]); Z5[q.index]=((q[F]-nn[F].iloc[:5].mean())/(wstd+1e-9)).abs().max(axis=1)
        q=g.drop(index=nn.index[:200]); Z200[q.index]=((q[F]-nn[F].iloc[:200].mean())/(nn[F].iloc[:200].std()+1e-9)).abs().max(axis=1)
    for nm,Z in (('N=5 transferred',Z5),('N=200 own',Z200)):
        m0=Z.notna(); print(f" ds{i} {nm}:",{f:round(ap((d.fam[m0&d.fam.isin(['normal',f])]==f).astype(int),Z[m0&d.fam.isin(['normal',f])]),3) for f in ['Reduction','Electric','Bearing','WorkRoll']})
print("B) drift: per-product maxZ, support = first 200 normals, AUPRC on query time-thirds")
for i in (4,5,6):
    d=D[i]; out=[]
    for p,g in d.groupby('prod'):
        s=g[g.y==0].iloc[:200]; q=g.drop(index=s.index)
        if len(q)<150: continue
        z=((q[F]-s[F].mean())/(s[F].std()+1e-9)).abs().max(axis=1); n=len(q)//3
        out.append([ap(q.y.iloc[a:b],z.iloc[a:b]) if q.y.iloc[a:b].sum()>0 else np.nan for a,b in ((0,n),(n,2*n),(2*n,len(q)))])
    print(f" ds{i}: early/mid/late AUPRC",np.nanmean(out,axis=0).round(3))
print("C) zero-shot surrogate (GBR outputs<-inputs, trained on normals of OTHER products), max standardized residual, leave-products-out")
cols=[c for c in D[6].columns if not c.startswith('Anomaly') and c not in('y','prod','fam')]
outc=[c for c in cols if c.startswith(('force','torque','gap','motor_power'))]; inp=[c for c in cols if c not in outc]
for i in (4,6):
    d=D[i]; ps=np.array(sorted(d['prod'].unique())); np.random.RandomState(0).shuffle(ps); r=[]
    for f in np.array_split(ps,5):
        te=d[d['prod'].isin(f)]; tr=d[(~d['prod'].isin(f))&(d.y==0)]; Z=[]
        for c in outc:
            m=GBR(max_iter=60).fit(tr[inp],tr[c]); rs=tr[c]-m.predict(tr[inp]); Z.append(np.abs(te[c]-m.predict(te[inp]))/(rs.std()+1e-9))
        z=np.max(Z,axis=0); r.append((ap(te.y,z),auc(te.y,z)))
    r=np.array(r); print(f" ds{i}: mean AUPRC {r[:,0].mean():.3f} AUROC {r[:,1].mean():.3f}  folds AUPRC {r[:,0].round(3)}")
