
import requests, polars as pl, zipfile, io, os, sys
sys.path.insert(0,'/content/work')
from concurrent.futures import ThreadPoolExecutor
W='/content/work'; UA={'User-Agent':'tsf-research-client/0.1'}
def read(z):
    for n in z.namelist():
        if '__MACOSX' in n: continue
        if n.endswith('.zip'): yield from read(zipfile.ZipFile(io.BytesIO(z.read(n))))
        elif n.endswith('.csv'): yield pl.read_csv(z.read(n),columns=['start_station_id','start_lat','start_lng'],schema_overrides={'start_station_id':pl.Utf8,'start_lat':pl.Float64,'start_lng':pl.Float64},ignore_errors=True).drop_nulls().group_by('start_station_id').agg(pl.len().alias('n'),pl.col('start_lat').median(),pl.col('start_lng').median())
def get(a):
    y,m=a; r=requests.get(f'https://s3.amazonaws.com/tripdata/{y}{m:02d}-citibike-tripdata.zip',headers=UA,timeout=300)
    if r.status_code!=200: print(y,m,r.status_code,flush=True); return None
    d=pl.concat(list(read(zipfile.ZipFile(io.BytesIO(r.content))))).with_columns(pl.lit(y).alias('y'),pl.lit(m).alias('m')); print(y,m,d.height,flush=True); return d
with ThreadPoolExecutor(3) as ex: R=[x for x in ex.map(get,[(2025,m) for m in range(1,13)]+[(2026,m) for m in range(1,12)]) if x is not None]
d=pl.concat(R); d.write_parquet(f'{W}/data/citi_station_months.parquet'); print('DONE',d.shape)
