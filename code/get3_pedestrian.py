
import requests, pandas as pd, io
W='/content/work'; UA={'User-Agent':'tsf-research-client/0.1'}
r=requests.get('https://data.melbourne.vic.gov.au/api/explore/v2.1/catalog/datasets/pedestrian-counting-system-monthly-counts-per-hour/exports/csv',params={'where':"sensing_date>=date'2025-11-20' and sensing_date<=date'2026-11-28'",'select':'location_id,sensing_date,hourday,pedestriancount','delimiter':','},headers=UA,timeout=600); r.raise_for_status()
q=pd.read_csv(io.StringIO(r.content.decode('utf-8-sig'))); print(len(q),q.iloc[0].to_dict(),flush=True); q['t']=pd.to_datetime(q.sensing_date)+pd.to_timedelta(q.hourday,unit='h'); d=q.pivot_table(index='t',columns='location_id',values='pedestriancount',aggfunc='sum').sort_index().asfreq('h'); d.columns=[f's{c}' for c in d.columns]; d.astype('float32').to_parquet(f'{W}/data/r3_pedestrian.parquet'); print('DONE',d.shape,d.index[0],d.index[-1],'<5% missing',int((d.isna().mean()<.05).sum()))
