
from calib3 import *
import pandas as pd
ext=[.01,.05,.95,.99]; ie=[0,2,12,14]; rows=[]
for p in ('divvy','cabi','auwind','npm'):
    y,x,c,ix=panel(p); need=CFG[p]['L0']+5*56*CFG[p]['step']+CFG[p]['H']; y=np.pad(y,((0,0),(0,max(0,need-y.shape[1]))),constant_values=np.nan); f9,fx=np.load(f'{W}/fc/chronos2_{p}.npy'),np.load(f'{W}/fc/chronos2x_{p}.npy'); a=[]; b=[]; h=[]
    for k in (1,2,3,4):
        w=Win(p,k,f9,y); s=np.arange(w.S); P,_,_,_=score(w,s,raw(w,s)); a.append(torch.nanmean(P[...,ie],1)); q=torch.tensor(fx[k].transpose(1,0,2,3),device=dev)[:,w.i0:]; q=torch.floor(q+.5) if p in COUNT else q; q=q.clamp(0) if p in NONNEG else q
        Y=w.Y[:,w.i0:].unsqueeze(-1); m=w.ok[:,w.i0:].unsqueeze(-1); t=torch.tensor(ext,device=dev); d=torch.nan_to_num(Y)-torch.nan_to_num(q); l=2*torch.maximum(t*d,(t-1)*d)*m; b.append(l.sum((1,2))/m.sum((1,2)).clamp(1)/w.sc.view(-1,1))
    A,Bb=torch.nanmean(torch.cat(a),0),torch.nanmean(torch.cat(b),0); rows.append(dict(panel=p,**{f'q{e}':round(float(100*(Bb[i]/A[i]-1)),1) for i,e in enumerate(ext)},mean=round(float(100*(Bb.sum()/A.sum()-1)),1)))
r=pd.DataFrame(rows); r.to_csv(f'{W}/res3/tailcheck.csv',index=False); print('native Chronos-2 quantiles vs Gaussian extrapolation, change of quantile loss in percent'); print(r.to_string(),flush=True); print('DONE')
