
import sys,json,time,os,numpy as np,pandas as pd,torch
W='/content/work'; name=sys.argv[1]; torch.set_float32_matmul_precision('high'); ND=60; AG=list(range(-4,56)); D=24
src=open(f'{W}/forecast.py').read(); a=src.index("Q=["); b=src.index("os.makedirs("); sys.argv=['x',name,'taxi']; exec(src[a:b])      # same model wrappers as the main experiment
J=json.load(open(f'{W}/data/launches.json')); G=[]; meta=[]
J['wind']=[x for x in J['wind'] if x['max2025']==0]
for p in ('bike','divvy','cabi','wind'):
    d=pd.read_parquet(f'{W}/data/'+('bike_ext' if p=='bike' else p)+'.parquet'); d=d if p=='wind' else d.loc[:'2026-11-30 23:00']; y=d.ffill().bfill(limit=24).fillna(0).to_numpy('float32').T; col={c:i for i,c in enumerate(d.columns)}; new={x['id'] for x in J[p]}; grp={}
    for x in J[p]:
        s0=d.index.get_loc(pd.Timestamp(x['start']))+D; T0=s0+168                    # first complete day of operation, launch after one week
        if T0-63*D<0 or T0+56*D>y.shape[1] or y[col[x['id']],s0:T0].mean()<.5: continue    # filter uses the first week only
        grp.setdefault(s0,[]).append(col[x['id']])
    for s0,r in sorted(grp.items()):
        T0=s0+168; act=np.where(y[:,T0-56*D:T0].mean(1)>=.5)[0]; act=np.array([i for i in act if d.columns[i] not in new and (y[i,T0-63*D:T0-56*D]>0).any()]); dn=np.random.default_rng(s0).permutation(act)[:ND]
        rows=np.r_[r,dn]; G.append((y,rows,s0)); meta.append(dict(p=p,s0=int(s0),date=str(d.index[T0])[:10],n=len(r),rows=[int(i) for i in rows],ids=[d.columns[i] for i in r]))
print(len(G),'launch dates',sum(m['n'] for m in meta),'new stations',flush=True)
S=[len(g[1]) for g in G]; off=np.cumsum([0]+S); qw=np.full((off[-1],len(AG),24,9),np.nan,'float32'); qp=qw.copy(); t0=time.time()
for ia,a in enumerate(AG):
    L=168+a*D; x=np.concatenate([g[0][g[1],g[2]:g[2]+L] for g in G]+[g[0][g[1],g[2]-56*D:g[2]-56*D+L] for g in G]); q=np.sort(f(np.ascontiguousarray(x),24),-1); qw[:,ia],qp[:,ia]=q[:off[-1]],q[off[-1]:]
    if ia%10==0: print(name,ia,round(time.time()-t0),'s',x.shape,flush=True)
np.savez(f'{W}/fc/real_{name}.npz',qw=qw,qp=qp,off=off); json.dump(meta,open(f'{W}/fc/real_meta.json','w')); print('DONE',flush=True)
