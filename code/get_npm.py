
import requests, pandas as pd, numpy as np, time
from urllib.parse import quote
W='/content/work'; UA={'User-Agent':'tsf-research-client/0.1'}; names=set()
for k in 'parser react testing css cli database http stream date validation graph logger math image security color router template'.split():
    r=requests.get('https://registry.npmjs.org/-/v1/search',params=dict(text=f'keywords:{k}',size=250),headers=UA,timeout=60)
    if r.ok: names|={o['package']['name'] for o in r.json()['objects']}
    else: print(k,r.status_code,flush=True)
    time.sleep(1)
names=sorted(n for n in names if not n.startswith('@')); pick=list(np.random.default_rng(0).permutation(names)[:640]); print('candidates',len(names),'picked',len(pick),flush=True); S={}
for i in range(0,len(pick),80):
    for t in range(6):
        r=requests.get('https://api.npmjs.org/downloads/range/2026-01-01:2026-12-15/'+','.join(pick[i:i+80]),headers=UA,timeout=60)
        if r.ok: break
        print(i,r.status_code,r.headers.get('Retry-After'),flush=True); time.sleep(float(r.headers.get('Retry-After') or 15*(t+1)))
    r.raise_for_status()
    for n,v in r.json().items():
        if v: S[n]=pd.Series({x['day']:x['downloads'] for x in v['downloads']},dtype='float64')
    time.sleep(2)
d=pd.DataFrame(S); d.index=pd.to_datetime(d.index); d=d.sort_index().asfreq('D'); d.astype('float32').to_parquet(f'{W}/data/npm.parquet'); print('DONE',d.shape,d.index[-1],'zero share',round(float((d==0).mean().mean()),4))
