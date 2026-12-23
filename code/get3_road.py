
import requests, pandas as pd, io
W='/content/work'; UA={'User-Agent':'tsf-research-client/0.1'}
j=requests.get('https://data.stadt-zuerich.ch/api/3/action/package_show',params={'id':'sid_dav_verkehrszaehlung_miv_od2031'},headers=UA,timeout=60).json(); R=[x['url'] for x in j['result']['resources'] if x['url'].endswith('.csv') and ('2025' in x['url'] or '2026' in x['url'])]; print(R,flush=True); q=[]
for u in R:
    r=requests.get(u,headers=UA,timeout=600); r.raise_for_status(); x=pd.read_csv(io.BytesIO(r.content),usecols=lambda c:c in('MSID','MessungDatZeit','AnzFahrzeuge')); print(u[-40:],len(x),flush=True); q.append(x)
q=pd.concat(q); q['t']=pd.to_datetime(q.MessungDatZeit); q=q[q.t>='2025-11-20']; q['v']=pd.to_numeric(q.AnzFahrzeuge,errors='coerce'); d=q.pivot_table(index='t',columns='MSID',values='v',aggfunc='mean').sort_index().asfreq('h'); d.astype('float32').to_parquet(f'{W}/data/r3_road.parquet'); print('DONE',d.shape,d.index[0],d.index[-1],'<5% missing',int((d.isna().mean()<.05).sum()))
