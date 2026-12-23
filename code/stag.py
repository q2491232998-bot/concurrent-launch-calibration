
"""exploratory fairness check: donor launches of the preceding period staggered over four weeks (Chronos-2, windows 2-4)"""
from calib3 import *
import os,time
src=open(f'{W}/forecast.py').read(); a=src.index("Q=["); b_=src.index("os.makedirs("); cfg=json.load(open(f'{W}/frozen3.json')); ns=dict(name='chronos2',torch=torch,np=np,os=os,W=W); exec(src[a:b_],ns); f=ns['f']; OFF=(7,14,21); os.makedirs(f'{W}/res_stag',exist_ok=True)
class At(Win):
    def __init__(s,p,launch,fc,y,seed):
        c=CFG[p]; _,ages=origins(p); s.p,s.k,s.ages,s.c=p,0,ages,c; o=launch+ages*c['step']; s.i0=int(-ages[0]); s.Y=torch.tensor(np.stack([y[:,i:i+c['H']] for i in o],1),device=dev); s.ok=~torch.isnan(s.Y); s.delay=np.ceil(np.arange(1,c['H']+1)/c['step']).astype(int)
        h=y[:,launch-c['L0']:launch]; sc=np.maximum(np.nan_to_num(np.nanmean(np.abs(h[:,c['m']:]-h[:,:-c['m']]),1)),1e-3); s.q=knots(torch.tensor(fc.transpose(1,0,2,3),device=dev),torch.tensor(sc,device=dev,dtype=torch.float32)); s.yj=torch.nan_to_num(s.Y)
        if p in COUNT: g=torch.Generator(device=dev).manual_seed(seed); s.yj=s.yj+torch.rand(s.yj.shape,device=dev,generator=g)-.5; s.q=jfloor(s.q)
        s.z=to_z(s.yj,s.q).clamp(-B,B); s.S,s.A,s.H=s.z.shape
def multi_map(ws,d,bw=3,hb=1):
    A,H=ws[0].A,ws[0].H; o=torch.empty(A,H,M,device=dev); I=torch.arange(A,device=dev).view(-1,1)+torch.arange(-bw,bw+1,device=dev); g=(I>=0)&(I<A); Z=[torch.where(w.ok,w.z,torch.nan)[d] for w in ws]
    for h in range(H):
        v=torch.cat([torch.where(g,z[:,I.clamp(0,A-1),x],torch.nan).permute(1,0,2).reshape(A,-1) for z in Z for x in range(max(0,h-hb),min(H,h+hb+1))],1); v=torch.sort(v,1)[0]; n=(~torch.isnan(v)).sum(1,keepdim=True); q=U*(n-1).clamp(0); l=q.long(); e=v.gather(1,l); o[:,h]=e+(q-l)*(v.gather(1,torch.minimum(l+1,(n-1).clamp(0)))-e)
    return o
for p in ('auwind','npm','divvy','cabi'):
    t0=time.time(); y,x,cols,idx=panel(p); c=CFG[p]; need=c['L0']+5*56*c['step']+c['H']; y=np.pad(y,((0,0),(0,max(0,need-y.shape[1]))),constant_values=np.nan); fc=np.load(f'{W}/fc/chronos2_{p}.npy'); launch,ages=origins(p); H=c['H']; out={}; day=24 if c['step']==24 else 1
    for k in (2,3,4):
        W4=[Win(p,k-1,fc,y)]
        for j,o in enumerate(OFF):
            L=launch[k-1]-o*day; q=np.stack([np.sort(f(np.ascontiguousarray(x[:,L-c['L0']:L+a*c['step']]),H),-1) for a in ages]); W4.append(At(p,L,q,y,100*k+j))
        print(p,k,'forecasts',round(time.time()-t0),'s',flush=True); w=Win(p,k,fc,y); pv=W4[0]; S=w.S; fo=folds(S); dn=[np.where(fo!=z)[0] for z in range(FOLDS)]; te=[np.where(fo==z)[0] for z in range(FOLDS)]; dl=int(w.delay.max())
        GG=[dict(pools(w,pv,d),staggered=multi_map(W4,d)) for d in dn]
        def add(n,fn):
            P,I=torch.empty(S,56,T,device=dev),torch.empty(S,56,2,device=dev)
            for z in range(FOLDS): a_,_,b,_=score(w,te[z],fn(te[z],z)); P[te[z]],I[te[z]]=a_,b
            out.setdefault(f'{n}|P',[]).append(P.half().cpu().numpy()); out.setdefault(f'{n}|I',[]).append(I.half().cpu().numpy())
        add('Raw',lambda s,z:raw(w,s))
        for g,l in (('mature','Mature'),('aligned','Aligned'),('staggered','Staggered'),('concurrent','Concurrent')):
            add(l,lambda s,z:none(w,s,GG[z][g])); add(f'{l} + tracker',lambda s,z:ours(w,s,GG[z][g],np.inf,cfg['eta']/dl,backtest=False)); add(f'{l} + TQA-E',lambda s,z:tqa_e(w,s,GG[z][g],cfg['tqa_e']/dl))
        def cr(s,z):
            nf=cptd_r(w,pv,dn[z]); V=[]
            for q in W4: e=copy.copy(q); e.z=q.z/nf(q).unsqueeze(-1); V.append(e)
            return none(w,s,multi_map(V,dn[z]))*nf(w)[s][:,:,None,None]
        add('Aligned + CPTD-R',lambda s,z:cptd(w,pv,dn[z],s,cptd_r,'aligned')); add('Staggered + CPTD-R',cr); add('Proposed',lambda s,z:ours(w,s,GG[z]['concurrent'],np.inf,cfg['eta']/dl,backtest=False)); print(p,k,'done',round(time.time()-t0),'s',flush=True)
    np.savez(f'{W}/res_stag/chronos2_{p}_main.npz',**{a_:np.stack(b) for a_,b in out.items()})
print('DONE',flush=True)
