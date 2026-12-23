
from calib3 import *
import pandas as pd, os
cfg=json.load(open(f'{W}/frozen3.json')); model=sys.argv[1]; Z=np.load(f'{W}/fc/real_{model}.npz'); meta=json.load(open(f'{W}/fc/real_meta.json')); off=Z['off']; qw,qp=Z['qw'],Z['qp']; Y={}
for p in {m['p'] for m in meta}:
    d=pd.read_parquet(f'{W}/data/'+('bike_ext' if p=='bike' else p)+'.parquet'); Y[p]=(d if p=='wind' else d.loc[:'2026-11-30 23:00']).to_numpy('float32').T
class G(Win):
    def __init__(s,p,y,s0,q,seed):
        s.p,s.k,s.ages,s.c=p,0,np.arange(-4,56),dict(m=24,L0=168,step=24,H=24); s.i0=4; T0=s0+168; o=T0+s.ages*24
        s.Y=torch.tensor(np.stack([y[:,i:i+24] for i in o],1),device=dev); s.ok=~torch.isnan(s.Y); s.delay=np.ones(24,int); h=np.nan_to_num(y[:,s0:T0]); sc=np.maximum(np.abs(h[:,24:]-h[:,:-24]).mean(1),1e-3)
        s.q=knots(torch.tensor(q,device=dev),torch.tensor(sc,device=dev,dtype=torch.float32)); s.yj=torch.nan_to_num(s.Y)
        if p in COUNT: g=torch.Generator(device=dev).manual_seed(seed); s.yj=s.yj+torch.rand(s.yj.shape,device=dev,generator=g)-.5; s.q=jfloor(s.q)
        s.z=to_z(s.yj,s.q).clamp(-B,B); s.S,s.A,s.H=s.z.shape; d=np.nanmean(np.abs(y[:,T0:T0+56*24]-y[:,T0-24:T0+55*24]),1); s.sc=torch.tensor(np.where(d>1e-6,d,np.nan),device=dev,dtype=torch.float32)
out={}
for i,m in enumerate(meta):
    y=Y[m['p']][m['rows']]; a,b=off[i],off[i+1]; w,pv=G(m['p'],y,m['s0'],qw[a:b],i),G(m['p'],y,m['s0']-56*24,qp[a:b],1000+i); n=m['n']; s=np.arange(n); d=np.arange(n,b-a); P=pools(w,pv,d); dl=1; grp='newwind' if m['p']=='wind' else 'newstations'
    pv.ok[:n]=False
    R={'Raw':lambda:raw(w,s),'Local-CP':lambda:local(w,s,'split',1.),'ACI':lambda:local(w,s,'aci',.01/dl),'PID (slow)':lambda:local(w,s,'pid',.15/dl),'PID (fast)':lambda:local(w,s,'pid',.4/dl),'Pooled-CP':lambda:none(w,s,P['mature']),'Aligned map':lambda:none(w,s,P['aligned']),'Mature pool + tracker':lambda:ours(w,s,P['mature'],np.inf,cfg['eta']/dl,backtest=False),'Concurrent map':lambda:none(w,s,P['concurrent']),
       'TQA-E':lambda:tqa_e(w,s,P['aligned'],cfg['tqa_e']/dl),'TQA-E + concurrent':lambda:tqa_e(w,s,P['concurrent'],cfg['tqa_e']/dl),'TQA-B':lambda:tqa_b(w,s,d,P['aligned'],cfg['tqa_b']),'CPTD-R':lambda:cptd(w,pv,d,s,cptd_r,'aligned'),'CPTD-R + concurrent':lambda:cptd(w,pv,d,s,cptd_r,'concurrent'),'Proposed':lambda:ours(w,s,P['concurrent'],float(cfg['kappa']),cfg['eta']/dl,backtest=False)}
    for k,f in R.items(): l,_,h,_=score(w,s,f()); out.setdefault((grp,k),[]).append((l.cpu().numpy(),h.cpu().numpy()))
os.makedirs(f'{W}/res_real',exist_ok=True)
for g in ('newstations','newwind'):
    o={}
    for (q,k),v in out.items():
        if q==g: o[f'{k}|P']=np.concatenate([x[0] for x in v])[None].astype('float16'); o[f'{k}|I']=np.concatenate([x[1] for x in v])[None].astype('float16')
    np.savez(f'{W}/res_real/{model}_{g}_main.npz',**o); print(model,g,o['Raw|I'].shape,flush=True)
print('DONE',flush=True)
