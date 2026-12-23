
import requests, polars as pl, os
from concurrent.futures import ThreadPoolExecutor
W='/content/work'
def get(m):
    f=f'{W}/raw/fhvhv_{m:02d}.parquet'
    if not os.path.exists(f):
        with requests.get(f'https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_2026-{m:02d}.parquet',stream=True,timeout=60) as r:
            r.raise_for_status()
            with open(f+'.part','wb') as o:
                for c in r.iter_content(1<<22): o.write(c)
        os.rename(f+'.part',f)
    d=(pl.scan_parquet(f).select(pl.col('pickup_datetime').dt.truncate('1h').alias('t'),pl.col('PULocationID').alias('s'))
       .group_by('t','s').len().collect())
    os.remove(f); print('month',m,d.height,flush=True); return d
with ThreadPoolExecutor(4) as ex: d=pl.concat(list(ex.map(get,range(1,11))))
d=d.group_by('t','s').agg(pl.col('len').sum()).to_pandas().pivot(index='t',columns='s',values='len').sort_index().asfreq('h').fillna(0)
d.columns=[f'zone_{c}' for c in d.columns]; d.astype('float32').to_parquet(f'{W}/data/taxi.parquet'); print('DONE',d.shape,d.index[0],d.index[-1])
