
import numpy as np, pandas as pd
W='/content/work'
# season, initial history L0, step between origins, horizon H, first/last origin age (in days), launch spacing (days)
CFG={'taxi':dict(m=24,L0=168,step=24,H=24,amin=-4),'bike':dict(m=24,L0=168,step=24,H=24,amin=-4),
     'divvy':dict(m=24,L0=168,step=24,H=24,amin=-4,start='2026-03-05'),'cabi':dict(m=24,L0=168,step=24,H=24,amin=-4,start='2026-03-05'),'auwind':dict(m=24,L0=168,step=24,H=24,amin=-4),'npm':dict(m=7,L0=28,step=1,H=7,amin=-14),
     'wind':dict(m=24,L0=168,step=24,H=24,amin=-4),'load':dict(m=24,L0=168,step=24,H=24,amin=-4),'price':dict(m=24,L0=168,step=24,H=24,amin=-4),
     'wiki':dict(m=7,L0=28,step=1,H=7,amin=-14)}
K,AMAX=5,56
def panel(p,ext=False):
    """Series kept using information from the first L0 steps only (no look-ahead selection)."""
    c=CFG[p]; d=pd.read_parquet(f'{W}/data/{p}'+('_ext' if ext else '')+'.parquet'); d=d.loc[c.get('start',str(d.index[0])):]; head=d.iloc[:c['L0']]
    if p in('taxi','bike'): d=d.loc[:,head.mean()>=1.0]
    if p in('divvy','cabi'): d=d.loc[:,head.mean()>=.5]
    if p=='npm': d=d.loc[:,head.mean()>=100]; d=d.iloc[:,np.sort(np.random.default_rng(0).permutation(d.shape[1])[:300])]
    if p=='bike' and d.shape[1]>600: d=d.iloc[:,np.sort(np.random.default_rng(0).permutation(d.shape[1])[:600])]
    if p in('load','price','wiki','wind','auwind'): d=d.loc[:,(d.iloc[:c['L0']].isna().mean()<=.05)&(d.isna().mean()<=.05)]
    y=d.to_numpy('float32').T
    x=pd.DataFrame(y.T).ffill().bfill(limit=c['L0']).to_numpy('float32').T   # model input; scoring uses y with NaN masked
    return y,x,list(d.columns),d.index
def origins(p):
    c=CFG[p]; ages=np.arange(c['amin'],AMAX)
    launch=c['L0']+np.arange(K)*AMAX*c['step']           # index of the first unseen step at launch
    return launch,ages

R3=('subway','pedestrian','road','temp','cran')
CFG.update({p:dict(m=24,L0=168,step=24,H=24,amin=-4,first=28*24) for p in R3[:4]}); CFG['cran']=dict(m=7,L0=28,step=1,H=7,amin=-14,first=49)
def panel3(p):
    c=CFG[p]; need=c['first']+6*AMAX*c['step']+c['H']; d=pd.read_parquet(f'{W}/data/r3_{p}.parquet').loc['2025-11-01' if p=='cran' else '2025-11-20':].iloc[:need]; assert len(d)==need,(p,len(d),need)
    n0=d.shape[1]; d=d.loc[:,d.isna().mean()<=.05]; h=d.iloc[:c['L0']].mean(); d=d.loc[:,h>=1.] if p in('subway','pedestrian','road') else d.loc[:,h>=20] if p=='cran' else d; n1=d.shape[1]
    d=d.iloc[:,np.sort(np.random.default_rng(0).permutation(d.shape[1])[:120])]; y=d.to_numpy('float32').T; x=d.ffill().bfill().to_numpy('float32').T; return y,x,list(d.columns),d.index,(n0,n1)
def launches3(p): c=CFG[p]; return c['first']+np.arange(6)*AMAX*c['step']
