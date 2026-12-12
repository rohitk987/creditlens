from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve, brier_score_loss
ROOT=Path(__file__).resolve().parent
FEATURES=['credit_limit','utilisation','late_months','max_delay','repayment_ratio']

def synthetic(n=30000):
    rng=np.random.default_rng(42)
    limit=np.clip(rng.lognormal(11.7,.85,n),10000,800000).round(-3)
    util=np.clip(rng.beta(2,2.7,n)*1.5,0,1.5)
    late=np.clip(rng.poisson(.55+1.5*util,n),0,6)
    delay=np.where(late>0,np.clip(rng.poisson(.7,n)+1,1,8),0)
    ratio=np.clip(rng.beta(2.1,5,n)/(1+.28*late),0,1)
    z=-2.8+1.3*util+.34*late+.22*delay-1.8*ratio-.28*np.log(limit/100000)
    y=rng.binomial(1,1/(1+np.exp(-z)))
    return pd.DataFrame(dict(credit_limit=limit,utilisation=util,late_months=late,max_delay=delay,repayment_ratio=ratio,default=y))

def real(path=None):
    if path:
        p=Path(path)
        df=pd.read_excel(p,header=1) if p.suffix.lower() in ['.xls','.xlsx'] else pd.read_csv(p)
    else:
        from ucimlrepo import fetch_ucirepo
        d=fetch_ucirepo(id=350); df=pd.concat([d.data.features,d.data.targets],axis=1)
    df.columns=[str(c).strip().upper() for c in df.columns]
    mapping={'X1':'LIMIT_BAL',**{f'X{i+6}':n for i,n in enumerate(['PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6'])},**{f'X{i+12}':f'BILL_AMT{i+1}' for i in range(6)},**{f'X{i+18}':f'PAY_AMT{i+1}' for i in range(6)}}
    df=df.rename(columns=mapping)
    target=next(c for c in ['Y','DEFAULT PAYMENT NEXT MONTH','DEFAULT.PAYMENT.NEXT.MONTH','DEFAULT'] if c in df)
    delays=df[['PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']].apply(pd.to_numeric,errors='coerce')
    bills=df[[f'BILL_AMT{i}' for i in range(1,7)]].apply(pd.to_numeric,errors='coerce')
    pays=df[[f'PAY_AMT{i}' for i in range(1,7)]].apply(pd.to_numeric,errors='coerce')
    limit=pd.to_numeric(df.LIMIT_BAL,errors='coerce').replace(0,np.nan)
    out=pd.DataFrame(dict(credit_limit=limit,utilisation=bills.clip(lower=0).mean(axis=1)/limit,late_months=(delays>0).sum(axis=1).where(delays.notna().all(axis=1)),max_delay=delays.max(axis=1).clip(lower=0),repayment_ratio=pays.sum(axis=1)/(bills.clip(lower=0).sum(axis=1).clip(lower=1)),default=pd.to_numeric(df[target],errors='coerce')))
    return out

def clean(df):
    df=df.replace([np.inf,-np.inf],np.nan).dropna().copy()
    df=df[(df.credit_limit>0)&df.default.isin([0,1])]
    df['utilisation']=df.utilisation.clip(0,1.5); df['repayment_ratio']=df.repayment_ratio.clip(0,1); df['late_months']=df.late_months.clip(0,6); df['max_delay']=df.max_delay.clip(0,8)
    df['default']=df.default.astype(int)
    return df

def run(demo=False,path=None):
    df=clean(synthetic() if demo else real(path))
    X=df[FEATURES]; y=df.default
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    models={'Logistic regression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)), 'Decision tree':DecisionTreeClassifier(max_depth=5,min_samples_leaf=80,random_state=42), 'Random forest':RandomForestClassifier(n_estimators=100,max_depth=9,min_samples_leaf=20,n_jobs=2,random_state=42)}
    results=[]; selected=None
    for name,m in models.items():
        m.fit(Xtr,ytr); p=m.predict_proba(Xte)[:,1]; pred=(p>=.5).astype(int)
        fpr,tpr,_=roc_curve(yte,p); ids=np.linspace(0,len(fpr)-1,min(100,len(fpr))).astype(int)
        results.append(dict(name=name,accuracy=accuracy_score(yte,pred),precision=precision_score(yte,pred,zero_division=0),recall=recall_score(yte,pred,zero_division=0),f1=f1_score(yte,pred,zero_division=0),auc=roc_auc_score(yte,p),brier=brier_score_loss(yte,p),roc=[[float(fpr[i]),float(tpr[i])] for i in ids]))
        if name=='Logistic regression':
            s,lr=m.steps[0][1],m.steps[1][1]; selected=dict(mean=s.mean_.tolist(),scale=s.scale_.tolist(),coef=lr.coef_[0].tolist(),intercept=float(lr.intercept_[0]),scores=np.round(p,8).tolist(),actual=yte.tolist())
    grouped=df.groupby('late_months').default.agg(['mean','size']).reset_index(); tab=pd.crosstab(df.late_months>0,y); chi,pv,_,_=chi2_contingency(tab)
    corr=df.corr(numeric_only=True); site=ROOT/'site'; site.mkdir(exist_ok=True)
    sns.set_theme(style='whitegrid'); fig,ax=plt.subplots(figsize=(7,5)); sns.heatmap(corr,annot=True,fmt='.2f',cmap='vlag',center=0,ax=ax); fig.tight_layout(); fig.savefig(site/'correlation.png',dpi=130); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4)); sns.histplot(data=df,x='utilisation',hue='default',bins=25,stat='density',common_norm=False,element='step',ax=ax); fig.tight_layout(); fig.savefig(site/'distribution.png',dpi=130); plt.close(fig)
    data=dict(demo=demo,source='Synthetic demonstration (not real bank records)' if demo else 'UCI Default of Credit Card Clients (Taiwan, 2005)',records=len(df),train=len(Xtr),test=len(Xte),rate=float(y.mean()),features=FEATURES,models=results,model=selected,groups=[dict(months=int(r.late_months),rate=float(r['mean']),count=int(r['size'])) for _,r in grouped.iterrows()],correlation=corr.round(3).to_dict(),chi2=float(chi),pvalue=float(pv),late_rate=float(df.loc[df.late_months>0,'default'].mean()),no_late_rate=float(df.loc[df.late_months==0,'default'].mean()))
    (site/'model.js').write_text('window.CREDITLENS = '+json.dumps(data,allow_nan=False,separators=(',',':'))+';\n')
    print(json.dumps({k:v for k,v in data.items() if k not in ['model','correlation','groups','models']},indent=2)); print(pd.DataFrame(results).drop(columns='roc').to_string(index=False)); return df, data
if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--demo',action='store_true'); parser.add_argument('--data'); a=parser.parse_args(); run(a.demo,a.data)
