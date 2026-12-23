
import sys,time,os,json,numpy as np,torch
sys.path.insert(0,'/content/work'); from common import *
name=sys.argv[1]; panels=sys.argv[2].split(','); smoke=len(sys.argv)>3
Q=[.1,.2,.3,.4,.5,.6,.7,.8,.9]; torch.set_float32_matmul_precision('high')
if name=='chronos2x': Q=[.01,.05,.95,.99]          # native extreme levels, only used to check the Gaussian tail assumption
if name in('chronos2','chronos2x'):
    from chronos import Chronos2Pipeline
    M=Chronos2Pipeline.from_pretrained('amazon/chronos-2',device_map='cuda',dtype=torch.float32)
    def f(x,H):
        q,_=M.predict_quantiles(torch.from_numpy(x)[:,None,:],prediction_length=H,quantile_levels=Q,batch_size=512)
        return torch.stack([a[0] for a in q]).float().cpu().numpy()
elif name=='tirex':
    from tirex import load_model
    M=load_model('NX-AI/TiRex',device='cuda',backend='torch')
    def f(x,H):
        q,_=M.forecast(context=torch.from_numpy(x),prediction_length=H,batch_size=2048); return q.float().cpu().numpy()
elif name=='timesfm25':
    import timesfm
    M=timesfm.TimesFM_2p5_200M_torch.from_pretrained('google/timesfm-2.5-200m-pytorch')
    M.compile(timesfm.ForecastConfig(max_context=1536,max_horizon=128,normalize_inputs=True,per_core_batch_size=1024,
        use_continuous_quantile_head=True,force_flip_invariance=True,infer_is_positive=True,fix_quantile_crossing=True))
    def f(x,H):
        _,q=M.forecast(horizon=H,inputs=list(x)); return np.asarray(q)[:,:H,1:10]
os.makedirs(f'{W}/fc',exist_ok=True)
for p in panels:
    y,x,cols,idx=panel(p); c=CFG[p]; launch,ages=origins(p); H=c['H']; S=len(cols); t0=time.time(); n=0
    ks=[0] if smoke else range(K); AA=[-4,0,55] if smoke else ages
    out=np.full((K,len(ages),S,H,len(Q)),np.nan,'float32')
    for k in ks:
        st=launch[k]-c['L0']
        for a in AA:
            o=launch[k]+a*c['step']
            if o+H>x.shape[1]: continue
            q=f(np.ascontiguousarray(x[:,st:o]),H); assert q.shape==(S,H,len(Q)),q.shape
            out[k,a-ages[0]]=np.sort(q,-1); n+=S
        print(name,p,'window',k,f'{n} fc {time.time()-t0:.0f}s',flush=True)
    if smoke:
        a=55-ages[0]; o=launch[0]+55*c['step']; Y=y[:,o:o+H]; q=out[0,a]
        print(name,p,'S',S,'T',y.shape[1],'last end',int(launch[-1]+55*c['step']+H),'MAE',float(np.nanmean(abs(Y-q[...,4]))),'naive',float(np.nanmean(abs(Y-y[:,o-c['m']*(7 if c['m']==24 else 1):][:,:H]))),'cov80',float(np.mean((Y>=q[...,0])&(Y<=q[...,8]))),'nan',float(np.isnan(q).mean()),flush=True)
    else: np.save(f'{W}/fc/{name}_{p}.npy',out)
print('DONE',name,torch.cuda.max_memory_allocated()/1e9,'GB',flush=True)
