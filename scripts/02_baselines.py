import sys, warnings, pandas as pd, numpy as np
warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingClassifier as GBM, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score as auc, average_precision_score as ap
root=sys.argv[1]
def ev(y,p): return (round(auc(y,p),3), round(ap(y,p),3)) if 0<y.sum()<len(y) else (None,None)
# ---------- Kaggle
k=pd.read_csv(f"{root}/iiot_kaggle/factory_sensor_simulator_2040.csv"); y=k.Failure_Within_7_Days.astype(int)
print("KAGGLE Operational_Hours alone AUROC/AUPRC:",ev(y,k.Operational_Hours))
print("  corr(OpHours,RUL)=%.3f ; fail rate by OpHours decile:"%k.Operational_Hours.corr(k.Remaining_Useful_Life_days), y.groupby(pd.qcut(k.Operational_Hours,10,labels=False)).mean().round(3).tolist())
# ---------- TCM
D={}
for i in range(1,7):
    d=pd.read_csv(f"{root}/tcm/tcm5_dataset_{i}.csv"); lab=[c for c in d.columns if c.startswith('Anomaly')]
    d['y']=(d[lab].sum(axis=1)>0).astype(int)
    d['prod']=d[['thickness_entry','thickness_exit','width','ys_entry']].astype(str).agg('|'.join,axis=1)
    fam=pd.Series('normal',index=d.index)
    for f in ['Reduction','Electric','Bearing','WorkRoll']:
        fam[d[[c for c in lab if f in c]].any(axis=1)]=f
    d['fam']=fam; D[i]=d
F=[c for c in D[1].columns if not c.startswith('Anomaly') and c not in('y','prod','fam')]
print("\nTCM 1) within-dataset, chronological 70/30. (AUROC,AUPRC)")
for i,d in D.items():
    n=int(.7*len(d)); tr,te=d.iloc[:n],d.iloc[n:]
    g=GBM(max_iter=300).fit(tr[F],tr.y); pg=g.predict_proba(te[F])[:,1]
    iso=IsolationForest(n_estimators=300,random_state=0).fit(tr.loc[tr.y==0,F]); pi=-iso.score_samples(te[F])
    # product-conditioned unsupervised: z-score per product using train normals, score = max |z|
    z=np.zeros(len(te)); 
    for p,gte in te.groupby('prod'):
        ref=tr[(tr['prod']==p)&(tr.y==0)][F]
        if len(ref)<20: ref=tr.loc[tr.y==0,F]
        zz=((gte[F]-ref.mean())/(ref.std()+1e-9)).drop(columns=[c for c in F if 'mileage' in c]).abs()
        z[te.index.get_indexer(gte.index)]=zz.max(axis=1)
    per={f:ev((te.fam[te.fam.isin(['normal',f])]==f).astype(int), pg[te.fam.isin(['normal',f]).values])[1] for f in ['Reduction','Electric','Bearing','WorkRoll'] if (te.fam==f).sum()>0}
    print(f" ds{i}: GBM-sup {ev(te.y,pg)} | IsoForest {ev(te.y,pi)} | per-product maxZ {ev(te.y,z)} | GBM AUPRC by family {per}")
print("\nTCM 2) cross-dataset zero-shot GBM (train all of src, test all of tgt)")
for src,tgt in [((3,),(4,)),((4,),(3,)),((3,4),(5,)),((3,4),(6,)),((1,2),(3,)),((5,),(6,))]:
    tr=pd.concat([D[s] for s in src]); g=GBM(max_iter=300).fit(tr[F],tr.y)
    for t in tgt: print(f" {src}->{t}: {ev(D[t].y,g.predict_proba(D[t][F])[:,1])}")
print("\nTCM 3) leave-products-out within ds4/ds6 (5 folds over products), zero-shot GBM")
for i in (4,6):
    d=D[i]; ps=np.array(sorted(d['prod'].unique())); rng=np.random.RandomState(0); rng.shuffle(ps); r=[]
    for f in np.array_split(ps,5):
        te=d[d['prod'].isin(f)]; tr=d[~d['prod'].isin(f)]
        g=GBM(max_iter=300).fit(tr[F],tr.y); r.append(ev(te.y,g.predict_proba(te[F])[:,1]))
    print(f" ds{i}: folds {r}  mean AUPRC {np.mean([x[1] for x in r]):.3f}")
print("\nTCM 4) leave-anomaly-family-out (train ds3+4 without family f, test ds3+4 chrono tail on f vs normal)")
d=pd.concat([D[3],D[4]]); 
tr=pd.concat([D[3].iloc[:14000],D[4].iloc[:14000]]); te=pd.concat([D[3].iloc[14000:],D[4].iloc[14000:]])
gall=GBM(max_iter=300).fit(tr[F],tr.y)
for f in ['Reduction','Electric','Bearing','WorkRoll']:
    g=GBM(max_iter=300).fit(tr.loc[tr.fam!=f,F],tr.y[tr.fam!=f]); m=te.fam.isin(['normal',f])
    print(f" held-out {f}: unseen {ev((te.fam[m]==f).astype(int),g.predict_proba(te.loc[m,F])[:,1])} | seen {ev((te.fam[m]==f).astype(int),gall.predict_proba(te.loc[m,F])[:,1])}  (n_pos={int((te.fam==f).sum())})")
print("\nTCM 5) few-shot per-product learning curve on ds6 (new product = task): K anomalies + 10K normals as support; rest of product = query. mean AUPRC over products x 3 seeds")
d=D[6]; sc=StandardScaler().fit(d[F])
for K in (1,3,5,10):
    A,B,C=[],[],[]
    for p,gp in d.groupby('prod'):
        if gp.y.sum()<K+8: continue
        rest=d[d['prod']!=p]
        g0=GBM(max_iter=200).fit(rest[F],rest.y)
        for s in range(3):
            rs=np.random.RandomState(s); sp=np.r_[rs.choice(gp.index[gp.y==1],K,False),rs.choice(gp.index[gp.y==0],10*K,False)]
            q=gp.drop(index=sp); S_=gp.loc[sp]
            A.append(ap(q.y,g0.predict_proba(q[F])[:,1]))                                   # zero-shot pooled
            lr=LogisticRegression(C=1,max_iter=500,class_weight='balanced').fit(sc.transform(S_[F]),S_.y); B.append(ap(q.y,lr.predict_proba(sc.transform(q[F]))[:,1]))  # support only
            w=np.r_[np.ones(len(rest)),np.full(len(S_),len(rest)/len(S_)/10)]
            g1=GBM(max_iter=200).fit(pd.concat([rest[F],S_[F]]),np.r_[rest.y,S_.y],sample_weight=w); C.append(ap(q.y,g1.predict_proba(q[F])[:,1]))  # pooled+support
    print(f" K={K}: zero-shot pooled {np.mean(A):.3f} | support-only LR {np.mean(B):.3f} | pooled+upweighted support {np.mean(C):.3f}  (tasks={len(A)//3})")
