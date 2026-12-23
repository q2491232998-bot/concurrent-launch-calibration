
import sys,time,os,numpy as np
sys.path.insert(0,'/content/work'); from common import *; import torch; torch.set_float32_matmul_precision('high')
name=sys.argv[1]; src=open(f'{W}/forecast.py').read(); a=src.index("Q=["); b=src.index("os.makedirs("); ns=dict(name=name,torch=torch,np=np,os=os,W=W); exec(src[a:b],ns); f=ns['f']; os.makedirs(f'{W}/fc3',exist_ok=True)
for p in sys.argv[2].split(','):
    y,x,cols,idx,n=panel3(p); c=CFG[p]; L=launches3(p); ages=origins(p)[1]; day=24 if c['step']==24 else 1; ST=[(-1,k,L[k]) for k in range(6)]+[(j,k,L[k-1]-o*day) for k in range(1,6) for j,o in enumerate((7,14,21))]; S,H=len(cols),c['H']; t0=time.time(); print(name,p,'series',n,S,str(idx[0]),str(idx[-1]),flush=True); assert min(s[2] for s in ST)-c['L0']>=0
    main=np.empty((6,len(ages),S,H,9),'float32'); stag=np.empty((5,3,len(ages),S,H,9),'float32')
    for i,a_ in enumerate(ages):
        X=np.concatenate([x[:,s[2]-c['L0']:s[2]+a_*c['step']] for s in ST]); q=np.sort(f(np.ascontiguousarray(X),H),-1).reshape(len(ST),S,H,9); assert np.isfinite(q).all()
        for z,(j,k,_) in enumerate(ST):
            if j<0: main[k,i]=q[z]
            else: stag[k-1,j,i]=q[z]
        if i%20==0: print(name,p,i,round(time.time()-t0),'s',flush=True)
    np.savez(f'{W}/fc3/{name}_{p}.npz',main=main,stag=stag); print(name,p,'saved',round(time.time()-t0),'s',flush=True)
print('ALL DONE',flush=True)
