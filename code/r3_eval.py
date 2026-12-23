
from calib3 import *
import os,time
cfg=json.load(open(f'{W}/frozen3.json')); exec(open(f'{W}/stag.py').read().split('class At(Win):')[1].join(['class At(Win):','']).split('\nfor p in (')[0])     # At, multi_map exactly as in round 2
class Tg(At):
    def __init__(s,p,launch,fc,y,seed): super().__init__(p,launch,fc,y,seed); c=CFG[p]; b=launch+(AMAX-1)*c['step']+c['H']; d=np.nanmean(np.abs(y[:,launch:b]-y[:,launch-c['m']:b-c['m']]),1); s.sc=torch.tensor(np.where(d>1e-6,d,np.nan),device=dev,dtype=torch.float32)
def evaluate(p,y,L,main,stag,ks,out):
    for k in ks:
        w=Tg(p,L[k],main[k],y,k); pv=At(p,L[k-1],main[k-1],y,100+k); day=24 if CFG[p]['step']==24 else 1; W4=[pv]+[At(p,L[k-1]-o*day,stag[k-1,j],y,1000+10*k+j) for j,o in enumerate((7,14,21))] if stag is not None else [pv]
        S=w.S; fo=folds(S); dn=[np.where(fo!=z)[0] for z in range(FOLDS)]; te=[np.where(fo==z)[0] for z in range(FOLDS)]; dl=int(w.delay.max()); GG=[dict(pools(w,pv,d),staggered=multi_map(W4,d)) for d in dn]
        def add(n,fn):
            P,I=torch.empty(S,56,T,device=dev),torch.empty(S,56,2,device=dev)
            for z in range(FOLDS): a_,_,b,_=score(w,te[z],fn(te[z],z)); P[te[z]],I[te[z]]=a_,b
            out.setdefault(f'{n}|P',[]).append(P.half().cpu().numpy()); out.setdefault(f'{n}|I',[]).append(I.half().cpu().numpy())
        add('Raw',lambda s,z:raw(w,s)); add('Local-CP',lambda s,z:local(w,s,'split',1.)); add('PID (fast)',lambda s,z:local(w,s,'pid',.4/dl))
        for g,l in (('mature','Mature'),('aligned','Aligned'),('staggered','Staggered'),('concurrent','Concurrent')):
            add(l,lambda s,z:none(w,s,GG[z][g])); add(f'{l} + tracker',lambda s,z:ours(w,s,GG[z][g],np.inf,cfg['eta']/dl,backtest=False)); add(f'{l} + TQA-E',lambda s,z:tqa_e(w,s,GG[z][g],cfg['tqa_e']/dl))
        out.setdefault('Proposed|P',[]).append(out['Concurrent + tracker|P'][-1]); out.setdefault('Proposed|I',[]).append(out['Concurrent + tracker|I'][-1]); print(p,'window',k,flush=True)
if __name__=='__main__':
    model,p=sys.argv[1:3]; out={}
    if p=='selftest':                                    # reproduce stored round-2 numbers on an old panel
        q='auwind'; y=panel(q)[0]; m=np.load(f'{W}/fc/{model}_{q}.npy'); evaluate(q,y,origins(q)[0],m,None,(1,2,3,4),out); z=np.load(f'{W}/res3/{model}_{q}_main.npz')
        for a_,b_ in (('Raw','Raw'),('Local-CP','Local-CP'),('PID (fast)','PID (fast)'),('Mature','Pooled-CP'),('Aligned','Aligned map'),('Concurrent','Concurrent map'),('Proposed','Proposed'),('Aligned + TQA-E','TQA-E')): print(a_,'max abs difference',*[float(np.nanmax(np.abs(np.stack(out[f'{a_}|{v}']).astype('float32')-z[f'{b_}|{v}'].astype('float32')))) for v in 'PI'],flush=True)
    else:
        y=panel3(p)[0]; f3=np.load(f'{W}/fc3/{model}_{p}.npz'); evaluate(p,y,launches3(p),f3['main'],f3['stag'],(1,2,3,4,5),out); os.makedirs(f'{W}/res_r3',exist_ok=True); np.savez(f'{W}/res_r3/{model}_{p}_main.npz',**{a_:np.stack(b) for a_,b in out.items()})
    print('DONE',flush=True)
