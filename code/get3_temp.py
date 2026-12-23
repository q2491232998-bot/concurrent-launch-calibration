
import requests, pandas as pd, numpy as np, io, time
from concurrent.futures import ThreadPoolExecutor
W='/content/work'; UA={'User-Agent':'tsf-research-client/0.1'}; B='https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly'
H=pd.read_csv(io.StringIO(requests.get(f'{B}/doc/ghcnh-station-list.csv',headers=UA,timeout=120).text),dtype=str,on_bad_lines='skip'); H=H[(pd.to_numeric(H.LATITUDE,errors='coerce')>25)&H.ICAO.notna()]; ids=list(np.random.default_rng(0).permutation(H.GHCN_ID.unique())[:260]); print('candidates',H.GHCN_ID.nunique(),flush=True)
def one(i,y):
    for k in range(3):
        try:
            r=requests.get(f'{B}/access/by-year/{y}/parquet/GHCNh_{i}_{y}.parquet',headers=UA,timeout=90)
            if r.status_code==200 and r.content[:4]==b'PAR1': return pd.read_parquet(io.BytesIO(r.content),columns=['DATE','temperature'])
            if r.status_code==404: return None
        except requests.RequestException: pass
        time.sleep(2)
def get(i):
    x=[one(i,y) for y in (2025,2026)]
    if any(v is None for v in x): return None
    q=pd.concat(x); q['t']=pd.to_datetime(q.DATE,errors='coerce').dt.round('h'); q['v']=pd.to_numeric(q.temperature,errors='coerce'); s=q.dropna(subset=['t','v']).groupby('t').v.mean().loc['2025-11-20':]; return s.rename(i) if len(s)>2000 else None
S=[]
with ThreadPoolExecutor(6) as ex:
    for n,s in enumerate(ex.map(get,ids)):
        if s is not None: S.append(s)
        if n%20==0: print(n,len(S),flush=True)
d=pd.concat(S,axis=1).sort_index().asfreq('h'); d.astype('float32').to_parquet(f'{W}/data/r3_temp.parquet'); print('DONE',d.shape,d.index[0],d.index[-1],'<5% missing to 24 Nov',int((d.loc[:'2026-11-24'].isna().mean()<.05).sum()))
