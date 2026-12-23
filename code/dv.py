
from calib3 import *
import pandas as pd,time
model,p=sys.argv[1:3]; grid=sys.argv[3]; t0=time.time(); y,x,cols,idx=panel(p); fc=np.load(f'{W}/fc/{model}_{p}.npy'); rows=[]; fo=None
for k in (1,2,3,4):
    w,pv=Win(p,k,fc,y),Win(p,k-1,fc,y); S=w.S; fo=folds(S); dn=[np.where(fo!=f)[0] for f in range(FOLDS)]; te=[np.where(fo==f)[0] for f in range(FOLDS)]; GG=[pools(w,pv,d) for d in dn]
    def add(n,f):
        P,I=torch.empty(S,56,T,device=dev),torch.empty(S,56,2,device=dev)
        for j in range(FOLDS): a,_,b,_=score(w,te[j],f(te[j],j)); P[te[j]],I[te[j]]=a,b
        for ph,r in summary(P,I).items(): rows.append(dict(model=model,panel=p,window=k,phase=ph,method=n,**r))
    add('raw',lambda s,j:raw(w,s))
    if grid=='main':
        for q in ('mature','aligned','concurrent'): add(f'pool {q}',lambda s,j:none(w,s,GG[j][q]))
        for q in ('aligned','concurrent'):
            for l in (.5,.9): add(f'tqa-b {l} {q}',lambda s,j:tqa_b(w,s,dn[j],GG[j][q],l))
            for g in (.005,.02,.05): add(f'tqa-e {g} {q}',lambda s,j:tqa_e(w,s,GG[j][q],g))
            add(f'cptd-m {q}',lambda s,j:cptd(w,pv,dn[j],s,cptd_m,q)); add(f'cptd-r {q}',lambda s,j:cptd(w,pv,dn[j],s,cptd_r,q))
        C=lambda j:GG[j]['concurrent']
        add('dsr1',lambda s,j:ours(w,s,C(j),64,.05)); add('dsr1 nobt',lambda s,j:ours(w,s,C(j),64,.05,backtest=False)); add('dsr1 nobt notrk',lambda s,j:ours(w,s,C(j),64,0.,backtest=False))
        for kp in (8,16,32,64,128): add(f'dsr2 {kp}',lambda s,j:dsr2(w,s,dn[j],C(j),kp))
        add('dsr2 32 bt',lambda s,j:dsr2(w,s,dn[j],C(j),32,backtest=True)); add('dsr2 32 trk',lambda s,j:dsr2(w,s,dn[j],C(j),32,eta=.05))
        for a in ('pid .15','pid .4'): add(a,lambda s,j:local(w,s,'pid',float(a[4:])))
    if grid=='trk':
        C=lambda j:GG[j]['concurrent']
        for e in (.02,.05,.1,.2,.4): add(f'map+trk {e}',lambda s,j:ours(w,s,C(j),np.inf,e))
        for e in (.1,.2): add(f'map+dp64+trk {e}',lambda s,j:ours(w,s,C(j),64,e,backtest=False))
        for kp in (128,256): add(f'map+dp{kp}',lambda s,j:ours(w,s,C(j),kp,0.,backtest=False))
    if grid=='dly':
        C=lambda j:GG[j]['concurrent']; D=int(w.delay.max())
        add('pool concurrent',lambda s,j:none(w,s,C(j)))
        for e in (.05,.1,.2,.4): add(f'map+trk {e}/D',lambda s,j:ours(w,s,C(j),np.inf,e/D))
        for e in (.02,.05): add(f'tqa-e {e}/D concurrent',lambda s,j:tqa_e(w,s,C(j),e/D)); add(f'tqa-e {e}/D aligned',lambda s,j:tqa_e(w,s,GG[j]['aligned'],e/D))
        for e in (.15,.4): add(f'pid {e}/D',lambda s,j:local(w,s,'pid',e/D))
        for e in (.01,): add(f'aci {e}/D',lambda s,j:local(w,s,'aci',e/D))
    if grid=='lpci': add('lpci',lambda s,j:lpci(w,pv,dn[j],s))
    print(k,round(time.time()-t0),'s',flush=True)
pd.DataFrame(rows).to_csv(f'{W}/dv_{grid}_{model}_{p}.csv',index=False); print('DONE',flush=True)
