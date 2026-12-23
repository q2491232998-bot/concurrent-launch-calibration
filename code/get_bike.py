
import requests, polars as pl, os, zipfile, io
from concurrent.futures import ThreadPoolExecutor
W='/content/work'
def get(m):
    f=f'{W}/raw/citi_{m:02d}.zip'
    if not os.path.exists(f):
        with requests.get(f'https://s3.amazonaws.com/tripdata/2026{m:02d}-citibike-tripdata.zip',stream=True,timeout=60) as r:
            r.raise_for_status()
            with open(f+'.part','wb') as o:
                for c in r.iter_content(1<<22): o.write(c)
        os.rename(f+'.part',f)
    out=[]
    def add(z):
        for n in z.namelist():
            if '__MACOSX' in n: continue
            if n.endswith('.zip'): add(zipfile.ZipFile(io.BytesIO(z.read(n))))
            elif n.endswith('.csv'):
                x=pl.read_csv(z.read(n),columns=['started_at','start_station_id'],schema_overrides={'start_station_id':pl.Utf8,'started_at':pl.Utf8},ignore_errors=True)
                out.append(x.with_columns(pl.col('started_at').str.slice(0,13).alias('t')).drop_nulls().group_by('t','start_station_id').len())
    add(zipfile.ZipFile(f)); d=pl.concat(out); os.remove(f); print('month',m,d['len'].sum(),flush=True); return d
with ThreadPoolExecutor(4) as ex: d=pl.concat(list(ex.map(get,range(1,11))))
d=d.group_by('t','start_station_id').agg(pl.col('len').sum()).to_pandas()
import pandas as pd
d['t']=pd.to_datetime(d['t'],format='%Y-%m-%d %H',errors='coerce'); d=d.dropna()
d=d.pivot(index='t',columns='start_station_id',values='len').sort_index().loc['2026-01-01':].asfreq('h').fillna(0)
d.columns=[f'st_{c}' for c in d.columns]; d.astype('float32').to_parquet(f'{W}/data/bike.parquet'); print('DONE',d.shape,d.index[0],d.index[-1])
