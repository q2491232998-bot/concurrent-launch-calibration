
import requests, pandas as pd, numpy as np, re, time
W='/content/work'; UA={'User-Agent':'tsf-research-client/0.1'}; t=requests.get('https://cran.r-project.org/src/contrib/PACKAGES',headers=UA,timeout=120).text; n=sorted(set(re.findall(r'^Package: (\S+)',t,re.M))); pick=list(np.random.default_rng(0).permutation(n)[:900]); print('packages',len(n),flush=True); S={}
for i in range(0,len(pick),50):
    for k in range(6):
        r=requests.get('https://cranlogs.r-pkg.org/downloads/daily/2025-11-01:2026-12-05/'+','.join(pick[i:i+50]),headers=UA,timeout=120)
        if r.ok: break
        print(i,r.status_code,flush=True); time.sleep(8*(k+1))
    r.raise_for_status()
    for v in r.json():
        if v.get('downloads'): S[v['package']]=pd.Series({x['day']:x['downloads'] for x in v['downloads'] if 'day' in x},dtype='float64')
    time.sleep(1)
d=pd.DataFrame(S); d.index=pd.to_datetime(d.index); d=d.sort_index().asfreq('D').fillna(0); d.astype('float32').to_parquet(f'{W}/data/r3_cran.parquet'); print('DONE',d.shape,d.index[0],d.index[-1],'mean>=20/day in first 28 days',int((d.iloc[:28].mean()>=20).sum()))
