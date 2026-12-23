import sys, pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_columns',100); pd.set_option('display.max_rows',200)
root=sys.argv[1]
print("="*30,"TCM")
for i in range(1,7):
    d=pd.read_csv(f"{root}/tcm/tcm5_dataset_{i}.csv")
    lab=[c for c in d.columns if c.startswith('Anomaly')]
    anyA=(d[lab].sum(axis=1)>0)
    pk=d[['thickness_entry','thickness_exit','width','ys_entry']].astype(str).agg('|'.join,axis=1)
    seg=(anyA!=anyA.shift()).cumsum(); segl=anyA.groupby(seg).agg(['first','size']); al=segl[segl['first']]['size']
    multi=(d[lab].sum(axis=1)>1).sum()
    resets=(d['work_roll_mileage_1'].diff()<0).sum()
    pc=pk.value_counts()
    print(f"\nds{i}: shape={d.shape} NaN={int(d.isna().sum().sum())} any_anom={anyA.sum()} ({anyA.mean():.2%}) products={pk.nunique()} rows/product min/med/max={pc.min()}/{int(pc.median())}/{pc.max()} anom_segs={len(al)} seglen med/min/max={al.median()}/{al.min()}/{al.max()} multilabel_rows={multi} roll_resets={resets}")
    print("  per-label:",{c.replace('Anomaly_',''):int(d[c].sum()) for c in lab if d[c].sum()>0})
    # anomalies per product
    ap=anyA.groupby(pk).agg(['size','sum']); print("  products with 0 anomalies:",(ap['sum']==0).sum(),"| anomalies/product min/med/max:",ap['sum'].min(),int(ap['sum'].median()),ap['sum'].max())
    # product switching: run lengths
    run=(pk!=pk.shift()).cumsum(); rl=pk.groupby(run).size(); print("  product runs:",len(rl),"runlen med/min/max",int(rl.median()),rl.min(),rl.max())
print("="*30,"KAGGLE")
k=pd.read_csv(f"{root}/iiot_kaggle/factory_sensor_simulator_2040.csv")
t='Failure_Within_7_Days'; y=k[t].astype(float)
num=k.select_dtypes('number')
print("corr with failure:\n",num.corrwith(y).sort_values(key=abs,ascending=False).head(10).round(4))
print("RUL by fail:\n",k.groupby(t)['Remaining_Useful_Life_days'].describe().round(1))
# which machine types have the sparse features
for c in ['Laser_Intensity','Hydraulic_Pressure_bar','Coolant_Flow_L_min','Heat_Index']:
    print(c, sorted(k.loc[k[c].notna(),'Machine_Type'].unique()))
# does feature distribution differ by machine type? (task heterogeneity)
core=['Temperature_C','Vibration_mms','Sound_dB','Oil_Level_pct','Coolant_Level_pct','Power_Consumption_kW','Operational_Hours']
g=k.groupby('Machine_Type')[core].mean()
print("between-type std of type means / overall std:\n",(g.std()/k[core].std()).round(4))
# quick learnability check without leakage (drop RUL)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
X=num.drop(columns=['Remaining_Useful_Life_days']); X['AI_Supervision']=k['AI_Supervision'].astype(int)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.3,random_state=0,stratify=y)
m=HistGradientBoostingClassifier(max_iter=200).fit(Xtr,ytr); p=m.predict_proba(Xte)[:,1]
print("GBM no-RUL: AUROC %.4f AUPRC %.4f (base rate %.4f)"%(roc_auc_score(yte,p),average_precision_score(yte,p),yte.mean()))
from sklearn.inspection import permutation_importance
s=Xte.sample(20000,random_state=0); pi=permutation_importance(m,s,yte.loc[s.index],n_repeats=2,random_state=0,scoring='roc_auc')
print(pd.Series(pi.importances_mean,index=X.columns).sort_values(ascending=False).head(8).round(4))
# per-type AUROC of the global model
te=Xte.assign(y=yte,p=p,mt=k.loc[Xte.index,'Machine_Type'])
a=te.groupby('mt').apply(lambda g: roc_auc_score(g.y,g.p)); print("per-type AUROC min/mean/max",a.min().round(4),a.mean().round(4),a.max().round(4))
