
import requests, pandas as pd, io, time
from concurrent.futures import ThreadPoolExecutor
W='/content/work'; UA={'User-Agent':'tsf-research-client/0.1'}; U='https://data.ny.gov/resource/5wq4-mkjj.csv'
def get(d):
    e=d+pd.Timedelta(days=4)-pd.Timedelta(hours=1)
    for k in range(8):
        try:
            r=requests.get(U,params={'$select':'transit_timestamp,station_complex_id,sum(ridership) as r','$where':f"transit_timestamp between '{d:%Y-%m-%dT%H:%M:%S}' and '{e:%Y-%m-%dT%H:%M:%S}' and transit_mode='subway'",'$group':'transit_timestamp,station_complex_id','$limit':200000},headers=UA,timeout=170); s=r.status_code
        except requests.RequestException as x: s=type(x).__name__
        if s==200: q=pd.read_csv(io.StringIO(r.text)); print(d.date(),len(q),flush=True); return q
        print(d.date(),s,flush=True); time.sleep(10*(k+1))
    raise RuntimeError(str(d))
with ThreadPoolExecutor(4) as ex: q=pd.concat(ex.map(get,pd.date_range('2025-11-20','2026-11-24',freq='4D')))
q['t']=pd.to_datetime(q.transit_timestamp); d=q.pivot_table(index='t',columns='station_complex_id',values='r',aggfunc='sum').sort_index().asfreq('h').fillna(0); d.columns=[f'c{c}' for c in d.columns]; d.astype('float32').to_parquet(f'{W}/data/r3_subway.parquet'); print('DONE',d.shape,d.index[0],d.index[-1])
