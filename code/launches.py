
import requests, io, zipfile, json, numpy as np, pandas as pd, polars as pl
from concurrent.futures import ThreadPoolExecutor
W='/content/work'; UA={'User-Agent':'tsf-research-client/0.1'}
C=dict(columns=['start_station_id','start_lat','start_lng'],schema_overrides={'start_station_id':pl.Utf8,'start_lat':pl.Float64,'start_lng':pl.Float64},ignore_errors=True)
def read(z):
    for n in z.namelist():
        if '__MACOSX' in n: continue
        if n.endswith('.zip'): yield from read(zipfile.ZipFile(io.BytesIO(z.read(n))))
        elif n.endswith('.csv'): yield pl.read_csv(z.read(n),**C).drop_nulls().group_by('start_station_id').agg(pl.len().alias('n'),pl.col('start_lat').median(),pl.col('start_lng').median())
SRC={'divvy':'https://divvy-tripdata.s3.amazonaws.com/{y}{m:02d}-divvy-tripdata.zip','cabi':'https://s3.amazonaws.com/capitalbikeshare-data/{y}{m:02d}-capitalbikeshare-tripdata.zip'}
def get(a):
    p,y,m=a; r=requests.get(SRC[p].format(y=y,m=m),headers=UA,timeout=200)
    if r.status_code!=200: print(a,r.status_code,flush=True); return None
    return pl.concat(list(read(zipfile.ZipFile(io.BytesIO(r.content))))).with_columns(pl.lit(p).alias('p'),pl.lit(y).alias('y'),pl.lit(m).alias('m'))
with ThreadPoolExecutor(6) as ex: R=[x for x in ex.map(get,[(p,y,m) for p in SRC for y in (2025,2026) for m in range(1,13) if not (y==2026 and m==12)]) if x is not None]
S=pl.concat(R+[pl.read_parquet(f'{W}/data/citi_station_months.parquet').with_columns(pl.lit('bike').alias('p')).select(R[0].columns)]).to_pandas()
key=lambda s:s.str.strip().str.replace(r'\\.0+$','',regex=True); S['k']=key(S.start_station_id); out={}
for p in ('bike','divvy','cabi'):
    f='bike_ext' if p=='bike' else p; d=pd.read_parquet(f'{W}/data/{f}.parquet').loc[:'2026-11-30 23:00']; day=(d>0).groupby(d.index.date).any(); q=S[S.p==p]; o=q[q.y==2025]; ids=set(o.k); P=o.groupby('k')[['start_lat','start_lng']].median().to_numpy(); L=q[q.y==2026].groupby('k')[['start_lat','start_lng']].median(); r=[]; n0=0
    for c in d.columns:
        s=day[c]
        if not s.any(): continue
        i=int(np.argmax(s.to_numpy()))
        if i<21 or i+63>len(s) or s.iloc[i:i+63].mean()<.9: continue
        n0+=1; k=key(pd.Series([c[3:]]))[0]
        if k in ids or k not in L.index: continue
        a=L.loc[k].to_numpy(); m=np.hypot((P[:,0]-a[0])*111320,(P[:,1]-a[1])*111320*np.cos(np.radians(a[0]))).min()
        if m<40: continue
        r.append(dict(id=c,start=str(day.index[i]),mean=round(float(d[c].iloc[i*24:(i+63)*24].mean()),3),nearest_old_m=round(float(m))))
    out[p]=r; print(p,'late starters',n0,'| not in 2025 and no old station within 40 m:',len(r),'| mean >=1/h:',sum(x['mean']>=1 for x in r),'| >=0.5/h:',sum(x['mean']>=.5 for x in r),flush=True)
# wind units
B='https://data.elexon.co.uk/bmrs/api/v1/datasets/B1610/stream'
for p in ('wind','auwind'):
    d=pd.read_parquet(f'{W}/data/{p}.parquet'); day=(d.fillna(0)>.5).groupby(d.index.date).any(); r=[]
    for c in d.columns:
        s=day[c]
        if not s.any(): continue
        i=int(np.argmax(s.to_numpy()))
        if i<21 or i+63>len(s) or s.iloc[i:i+63].mean()<.8: continue
        r.append(dict(id=c,start=str(day.index[i]),mean=round(float(d[c].iloc[i*24:(i+63)*24].mean()),2)))
    if p=='wind':
        for x in r:
            mx=0.
            for m in range(1,13):
                q=requests.get(B,params=dict(settlementDateFrom=f'2025-{m:02d}-10',settlementDateTo=f'2025-{m:02d}-14',bmUnit=x['id']),headers=UA,timeout=60); mx=max([mx]+[abs(v['quantity'] or 0) for v in q.json()]) if q.ok else mx
            x['max2025']=mx
    out[p]=r; print(p,r,flush=True)
json.dump(out,open(f'{W}/data/launches.json','w')); print('DONE',flush=True)
