
import requests, pandas as pd, numpy as np, time
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor
W='/content/work'; UA={'User-Agent':'tsf-research-client/0.1'}; B='https://wikimedia.org/api/rest_v1/metrics/pageviews'
names=set()
for m in ['09','10','11']:   # selection uses 2025 popularity only
    r=requests.get(f'{B}/top/en.wikipedia/all-access/2025/{m}/all-days',headers=UA,timeout=60); r.raise_for_status()
    names|={a['article'] for a in r.json()['items'][0]['articles']}
names=sorted(n for n in names if ':' not in n and n!='Main_Page')
pick=list(np.random.default_rng(0).permutation(names)[:900]); print('candidates',len(names),flush=True)
import os, json, hashlib, threading
os.makedirs(f'{W}/raw/wiki',exist_ok=True); lock=threading.Lock(); nxt=[time.time()]
def slot(extra=0):
    with lock:
        t=max(time.time(),nxt[0])+extra; nxt[0]=t+1.0
    time.sleep(max(0,t-time.time()))
def get(n):
    f=f'{W}/raw/wiki/'+hashlib.md5(n.encode()).hexdigest()+'.json'
    if os.path.exists(f): return pd.Series(json.load(open(f)),name=n)
    for k in range(12):
        slot(); r=requests.get(f'{B}/per-article/en.wikipedia/all-access/user/{quote(n,safe="")}/daily/20260101/20261215',headers=UA,timeout=60)
        if r.status_code==200:
            v={i['timestamp'][:8]:i['views'] for i in r.json()['items']}; json.dump(v,open(f,'w')); return pd.Series(v,name=n)
        if r.status_code==404: return None
        print(r.status_code,'retry-after',r.headers.get('Retry-After'),flush=True); time.sleep(min(float(r.headers.get('Retry-After',30)),120))
    raise RuntimeError(f'gave up on {n}: {r.status_code}')
s=[get(n) for n in pick if os.path.exists(f'{W}/raw/wiki/'+hashlib.md5(n.encode()).hexdigest()+'.json')]
print('kept',len(s),'of',len(pick),flush=True)
d=pd.concat(s,axis=1); d.index=pd.to_datetime(d.index); d=d.sort_index().asfreq('D')
d.astype('float32').to_parquet(f'{W}/data/wiki.parquet'); print('DONE',d.shape,d.index[0],d.index[-1],'nan',float(d.isna().mean().mean()))
