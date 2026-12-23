
import requests, pandas as pd, time, json
from concurrent.futures import ThreadPoolExecutor
W='/content/work'; UA={'User-Agent':'tsf-research-client/0.1'}; B='https://data.elexon.co.uk/bmrs/api/v1'
u=sorted({b['nationalGridBmUnit'] for b in requests.get(f'{B}/reference/bmunits/all',headers=UA,timeout=60).json() if b.get('fuelType')=='WIND' and b.get('nationalGridBmUnit')})
days=pd.date_range('2026-01-01','2026-12-08',freq='7D'); tasks=[(d,u[i:i+48]) for d in days for i in range(0,len(u),48)]
def get(a):
    d,b=a
    for k in range(6):
        r=requests.get(f'{B}/datasets/B1610/stream',params=dict(settlementDateFrom=str((d+pd.Timedelta(days=6)).date()),settlementDateTo=str((d+pd.Timedelta(days=7)).date()),bmUnit=b),headers=UA,timeout=90)
        if r.status_code==200:
            q=pd.DataFrame(r.json()); return q[['nationalGridBmUnitId','halfHourEndTime','quantity']] if len(q) else None
        print(d.date(),r.status_code,flush=True); time.sleep(10*(k+1))
    raise RuntimeError('failed')
out=[]
with ThreadPoolExecutor(3) as ex:
    for n,x in enumerate(ex.map(get,tasks)):
        if x is not None: out.append(x)
        if n%60==0: print(n,'/',len(tasks),flush=True)
d=pd.concat(out).drop_duplicates(['nationalGridBmUnitId','halfHourEndTime'])
d['t']=(pd.to_datetime(d.halfHourEndTime)-pd.Timedelta(minutes=30)).dt.floor('h')
g=d.groupby(['t','nationalGridBmUnitId']).quantity; h=g.sum().where(g.count()==2).unstack().sort_index().asfreq('h')
h=pd.read_parquet(f'{W}/data/wind.parquet').combine_first(h.astype('float32')).asfreq('h')
h.astype('float32').to_parquet(f'{W}/data/wind.parquet'); print('DONE',h.shape,h.index[0],h.index[-1],'nan',round(float(h.isna().mean().mean()),3),'units <5% missing',int((h.isna().mean()<.05).sum()))
