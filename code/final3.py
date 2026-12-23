
from calib3 import *
cfg=json.load(open(f'{W}/frozen3.json')); model,p,part=sys.argv[1:4]; t0=time.time(); y,x,cols,idx=panel(p); need=CFG[p]['L0']+5*56*CFG[p]['step']+CFG[p]['H']; y=np.pad(y,((0,0),(0,max(0,need-y.shape[1]))),constant_values=np.nan)   # targets beyond the end of the data are missing
fc=np.load(f'{W}/fc/{model}_{p}.npy'); out={}
def prop(w,sel,G): dl=int(w.delay.max()); return ours(w,sel,G,float(cfg['kappa']),cfg['eta']/dl,backtest=False)
for k in (1,2,3,4):
    w,pv=Win(p,k,fc,y),Win(p,k-1,fc,y); S=w.S; fo=folds(S); dn=[np.where(fo!=f)[0] for f in range(FOLDS)]; te=[np.where(fo==f)[0] for f in range(FOLDS)]; GG=[pools(w,pv,d) for d in dn]; dl=int(w.delay.max())   # feedback steps are divided by the delay, for every method
    def add(n,f):
        P,I,H_=torch.empty(S,56,T,device=dev),torch.empty(S,56,2,device=dev),torch.empty(S,56,T,device=dev)
        for j in range(FOLDS): a,h,b,_=score(w,te[j],f(te[j],j)); P[te[j]],I[te[j]],H_[te[j]]=a,b,h
        out.setdefault(f'{n}|P',[]).append(P.half().cpu().numpy()); out.setdefault(f'{n}|I',[]).append(I.half().cpu().numpy())
    if part=='main':
        add('Raw',lambda s,j:raw(w,s)); add('Local-CP',lambda s,j:local(w,s,'split',1.)); add('ACI',lambda s,j:local(w,s,'aci',.01/dl)); add('PID (slow)',lambda s,j:local(w,s,'pid',.15/dl)); add('PID (fast)',lambda s,j:local(w,s,'pid',.4/dl))
        add('Pooled-CP',lambda s,j:none(w,s,GG[j]['mature']))
        for q,t in (('aligned',''),('concurrent',' + concurrent')):
            add('TQA-B'+t,lambda s,j:tqa_b(w,s,dn[j],GG[j][q],cfg['tqa_b'])); add('TQA-E'+t,lambda s,j:tqa_e(w,s,GG[j][q],cfg['tqa_e']/dl)); add('CPTD-M'+t,lambda s,j:cptd(w,pv,dn[j],s,cptd_m,q)); add('CPTD-R'+t,lambda s,j:cptd(w,pv,dn[j],s,cptd_r,q))
        add('Aligned map',lambda s,j:none(w,s,GG[j]['aligned'])); add('Concurrent map',lambda s,j:none(w,s,GG[j]['concurrent'])); add('Proposed',lambda s,j:prop(w,s,GG[j]['concurrent']))
        for e in cfg['frontier']: add(f'eta={e}',lambda s,j:ours(w,s,GG[j]['concurrent'],float(cfg['kappa']),e/dl,backtest=False))
    elif part=='dev':                                    # same pools with and without tracker on the development panels (descriptive)
        add('Raw',lambda s,j:raw(w,s))
        for q,l in (('mature','Mature'),('aligned','Aligned'),('concurrent','Concurrent')): add(l,lambda s,j:none(w,s,GG[j][q])); add(l+' + tracker',lambda s,j:ours(w,s,GG[j][q],np.inf,cfg['eta']/dl,backtest=False))
        add('Proposed',lambda s,j:prop(w,s,GG[j]['concurrent']))
    elif part=='post':                                   # exploratory, added after the protocol run
        add('Mature pool + tracker',lambda s,j:ours(w,s,GG[j]['mature'],np.inf,cfg['eta']/dl,backtest=False)); add('Aligned pool + tracker',lambda s,j:ours(w,s,GG[j]['aligned'],np.inf,cfg['eta']/dl,backtest=False))
    else: add('LPCI',lambda s,j:lpci(w,pv,dn[j],s))
    print(model,p,part,k,round(time.time()-t0),'s',flush=True)
np.savez(f'{W}/'+('res_dev/' if part=='dev' else 'res3/')+f'{model}_{p}_{part}.npz',**{k:np.stack(v) for k,v in out.items()}); print('DONE',flush=True)
