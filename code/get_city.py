
import requests, polars as pl, pandas as pd, os, zipfile, io, sys
from concurrent.futures import ThreadPoolExecutor
W='/content/work'; UA={'User-Agent':'tsf-research-client/0.1'}
SRC={'divvy':'https://divvy-tripdata.s3.amazonaws.com/2026{m:02d}-divvy-tripdata.zip','cabi':'https://s3.amazonaws.com/capitalbikeshare-data/2026{m:02d}-capitalbikeshare-tripdata.zip'}
def read(z):
    for n in z.namelist():
        if '__MACOSX' in n: continue
        if n.endswith('.zip'): yield from read(zipfile.ZipFile(io.BytesIO(z.read(n))))
        elif n.endswith('.csv'): yield pl.read_csv(z.read(n),columns=['started_at','start_station_id','start_lat','start_lng'],schema_overrides={'start_station_id':pl.Utf8,'started_at':pl.Utf8,'start_lat':pl.Float64,'start_lng':pl.Float64},ignore_errors=True)
def get(a):
    p,m=a; r=requests.get(SRC[p].format(m=m),headers=UA,timeout=120)
    if r.status_code!=200: print(p,m,r.status_code,flush=True); return p,None
    d=pl.concat(list(read(zipfile.ZipFile(io.BytesIO(r.content))))).drop_nulls(['started_at','start_station_id']); print(p,m,d.height,flush=True)
    return p,d.with_columns(pl.col('started_at').str.slice(0,13).alias('t')).group_by('t','start_station_id').len()
with ThreadPoolExecutor(6) as ex: R=list(ex.map(get,[(p,m) for p in SRC for m in range(1,12)]))
for p in SRC:
    d=pl.concat([x for q,x in R if q==p and x is not None]).group_by('t','start_station_id').agg(pl.col('len').sum()).to_pandas(); d['t']=pd.to_datetime(d.t.str.replace('T',' '),format='%Y-%m-%d %H',errors='coerce'); d=d.dropna()
    d=d.pivot(index='t',columns='start_station_id',values='len').sort_index().loc['2026-01-01':].asfreq('h').fillna(0); d.columns=[f'st_{c}' for c in d.columns]; d.astype('float32').to_parquet(f'{W}/data/{p}.parquet'); print('DONE',p,d.shape,d.index[0],d.index[-1],flush=True)
