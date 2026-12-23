
import requests, io, zipfile, pandas as pd, polars as pl, re
from concurrent.futures import ThreadPoolExecutor
W='/content/work'; UA={'User-Agent':'tsf-research-client/0.1'}; B='https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/2026/MMSDM_2026_{m:02d}/MMSDM_Historical_Data_SQLLoader/DATA/PUBLIC_ARCHIVE%23{t}%23FILE01%232026{m:02d}010000.zip'
def table(t,m,cols):
    r=requests.get(B.format(m=m,t=t),headers=UA,timeout=300); r.raise_for_status(); z=zipfile.ZipFile(io.BytesIO(r.content)); raw=z.read(z.namelist()[0]); L=raw.split(b'\n',2); head=L[1].decode().strip().split(',')
    d=pl.read_csv(io.BytesIO(raw),skip_rows=1,has_header=True,infer_schema=False,truncate_ragged_lines=True,ignore_errors=True); return d.filter(pl.col(d.columns[0])=='D').select(cols)
g=table('GENUNITS',11,['GENSETID','CO2E_ENERGY_SOURCE','REGISTEREDCAPACITY']); a=table('DUALLOC',11,['DUID','GENSETID']).unique()
w=g.filter(pl.col('CO2E_ENERGY_SOURCE').str.to_lowercase()=='wind').join(a,on='GENSETID',how='left'); ids=set(w['DUID'].drop_nulls().to_list())|set(w['GENSETID'].to_list()); print('wind ids',len(ids),flush=True)
def get(m):
    d=table('DISPATCH_UNIT_SCADA',m,['SETTLEMENTDATE','DUID','SCADAVALUE']).filter(pl.col('DUID').is_in(list(ids))).with_columns(pl.col('SETTLEMENTDATE').str.to_datetime('%Y/%m/%d %H:%M:%S'),pl.col('SCADAVALUE').cast(pl.Float64))
    d=d.with_columns((pl.col('SETTLEMENTDATE')-pl.duration(minutes=5)).dt.truncate('1h').alias('t')).group_by('t','DUID').agg(pl.col('SCADAVALUE').mean().alias('v'),pl.len().alias('n')); print(m,d.height,d['DUID'].n_unique(),flush=True); return d
with ThreadPoolExecutor(3) as ex: d=pl.concat(list(ex.map(get,range(1,12))))
d=d.filter(pl.col('n')>=6).to_pandas().pivot_table(index='t',columns='DUID',values='v').sort_index().loc['2026-01-01':].asfreq('h'); d.astype('float32').to_parquet(f'{W}/data/auwind.parquet'); print('DONE',d.shape,d.index[0],d.index[-1],'units <5% missing',int((d.isna().mean()<.05).sum()))
