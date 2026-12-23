
import copy
from calib2 import *
import calib2
# ---------- donor pools: G[A,H,M] ----------
def pools(w,pv,d,which=('mature','aligned','concurrent')):
    g={}
    if 'mature' in which: g['mature']=mature_map(pv,d)                          # preceding period, ages >=28 days, no age matching
    if 'aligned' in which: g['aligned']=prev_map(pv,d)                          # preceding period, same age (complete donor trajectories)
    if 'concurrent' in which: g['concurrent']=donor_conc(w,d,28,prev=pv,prev_days=14)  # same calendar period, simulated launch
    return g
def level(G,lv):
    """donor quantile at per-series levels lv[S,T] for every horizon; outside [0,1] the extreme donor quantile is doubled (stands in for an infinite interval)"""
    v=g_inv(G,lv.clamp(.5/M,1-.5/M)); big=((lv>1)|(lv<0)).unsqueeze(1); return torch.where(big,2*v,v)
def daily(w,f):
    """mean over horizons of f(z) per series and origin, NaN where nothing was observed"""
    m=w.ok.float(); n=m.sum(2); return torch.where(n>0,(f(w.z)*m).sum(2)/n.clamp(1),torch.nan)
def known(w,i): return max(0,i-int(w.delay.max())+1)                              # origins 0..known-1 are completely observed at i
def nanmean(x,d): return torch.nan_to_num(torch.nanmean(x,d))
# ---------- personalisation layers ----------
def none(w,sel,G): return torch.stack([level(G[i],TAU.expand(len(sel),T)) for i in range(w.A)],1)
def tqa_b(w,sel,d,G,lam=.9,beta=.8):
    """TQA-B (Lin et al. 2022), one-sided: rank of the series' discounted past error among donors -> budget-neutral shift of the level"""
    S=len(sel); up,lo=daily(w,lambda z:z.clamp(0)),daily(w,lambda z:(-z).clamp(0)); out=[]; a=torch.minimum(TAU,1-TAU); C=(a/(1-a))**2
    for i in range(w.A):
        k=known(w,i)
        if k==0: out.append(level(G[i],TAU.expand(S,T))); continue
        wt=beta**torch.arange(k-1,-1,-1,device=dev).float(); e=[(torch.nan_to_num(x[:,:k])*wt).sum(1) for x in (up,lo)]
        r=[((q[d].unsqueeze(0)<q[sel].unsqueeze(1)).float().sum(1)+.5*(q[d].unsqueeze(0)==q[sel].unsqueeze(1)).float().sum(1))/(len(d)+1) for q in e]
        rr=torch.where(TAU>.5,r[0].unsqueeze(1),r[1].unsqueeze(1)); x=rr-(1-a); dl=torch.where(x<0,C*x,x); al=a-lam*dl; lv=torch.where(TAU>.5,1-al,al); lv=torch.where(TAU==.5,TAU,lv); out.append(torch.sort(level(G[i],lv),-1)[0])
    return torch.stack(out,1)
def tqa_e(w,sel,G,gam):
    """TQA-E: error-based update of the level at which the donor distribution is read"""
    S=len(sel); z,ok=w.z[sel],w.ok[sel]; lv=TAU.expand(S,T).clone(); v=torch.empty(S,w.A,w.H,T,device=dev); D=int(w.delay.max())
    for i in range(w.A):
        t=i-D
        if t>=w.i0:
            m=ok[:,t].unsqueeze(-1).float(); n=m.sum(1); e=torch.where(n>0,TAU-((z[:,t].unsqueeze(-1)<=v[:,t]).float()*m).sum(1)/n.clamp(1),0.); lv=torch.where((lv>=0)&(lv<=1),lv+gam*e,lv+gam*(TAU-lv))
        v[:,i]=torch.sort(level(G[i],lv),-1)[0]
    return v
def cptd_m(w,pv,d):
    """CPTD-M normaliser: mean absolute error of each series so far; the donor pool is built from normalised scores"""
    def norm(q):
        a=daily(q,torch.abs); return torch.stack([torch.where(torch.tensor(known(q,i)>0,device=dev),nanmean(a[:,:max(1,known(q,i))],1),.8) for i in range(q.A)],1).clamp(.1)
    return norm
def cptd_r(w,pv,d,lam=1.):
    """CPTD-R normaliser: average cross-sectional rank of past errors, shrunk to 0.5 and mapped back through the donors"""
    def norm(q):
        a=daily(q,torch.abs); med=torch.nanmedian(a[d],0)[0].clamp(1e-3); o=[]; sd=torch.sort(torch.nan_to_num(a[d],nan=1e6),0)[0]; nd=(~torch.isnan(a[d])).sum(0).clamp(1)
        F=(torch.searchsorted(sd.T.contiguous(),torch.nan_to_num(a,nan=0.).T.contiguous()).T/nd).clamp(0,1); F=torch.where(torch.isnan(a),torch.nan,F); nr=a/med
        for i in range(q.A):
            k=known(q,i)
            if k==0: o.append(torch.ones(q.S,device=dev)); continue
            n=(~torch.isnan(F[:,:k])).sum(1); qh=(.5*lam+torch.nan_to_num(F[:,:k]).sum(1))/(n+lam); s=torch.sort(nanmean(nr[d,:k],1))[0]; o.append(s[(qh*(len(s)-1)).round().long().clamp(0,len(s)-1)])
        return torch.stack(o,1).clamp(.1)
    return norm
def cptd(w,pv,d,sel,make,pool):
    norm=make(w,pv,d); a,b=copy.copy(w),copy.copy(pv); mw,mp=norm(w),norm(pv); a.z=w.z/mw.unsqueeze(-1); b.z=pv.z/mp.unsqueeze(-1); G=pools(a,b,d,(pool,))[pool]
    return none(w,sel,G)*mw[sel][:,:,None,None]
def lpci(w,pv,d,sel,seed=0,win=20,gam=.8):
    """LPCI (Batra et al. 2023): quantile forest on lagged, smoothed residuals pooled over donors; horizon and age added as covariates; fitted once per window"""
    from quantile_forest import RandomForestQuantileRegressor as Q
    def feats(q,ser):
        a=torch.nan_to_num(daily(q,lambda z:z)[ser]); L=int(q.delay.max()); X=torch.zeros(len(ser),q.A,win,device=dev); e=torch.zeros_like(a); s=torch.zeros(len(ser),device=dev)
        for i in range(q.A): s=gam*s+a[:,i]; e[:,i]=s/(i+1)
        for l in range(win):
            j=torch.arange(q.A,device=dev)-L-l; X[:,:,l]=torch.where(j>=0,e[:,j.clamp(0)],0.)
        n,A,H=len(ser),q.A,q.H; X=X.unsqueeze(2).expand(n,A,H,win); h=torch.arange(H,device=dev).view(1,1,H,1).expand(n,A,H,1); g=torch.arange(A,device=dev).view(1,A,1,1).expand(n,A,H,1); return torch.cat([X,h,g],-1).reshape(-1,win+2)
    X,y,ok=feats(pv,d),pv.z[d].reshape(-1),pv.ok[d].reshape(-1); ix=torch.nonzero(ok).flatten(); ix=ix[torch.randperm(len(ix),device=dev,generator=torch.Generator(device=dev).manual_seed(seed))[:40000]]
    f=Q(n_estimators=60,min_samples_leaf=40,max_features=.33,n_jobs=4,random_state=seed).fit(X[ix].cpu().numpy(),y[ix].cpu().numpy())
    v=f.predict(feats(w,sel).cpu().numpy(),quantiles=TAU.cpu().tolist()); return torch.sort(torch.tensor(v,device=dev,dtype=torch.float32).view(len(sel),w.A,w.H,T),-1)[0]
def dsr2(w,sel,d,G,kap,backtest=False,eta=0.):
    """revised DSR: the series' own evidence is its rank among donors at the SAME origin and horizon, so shocks shared by all series cancel"""
    S=len(sel); z,ok=w.z[sel],w.ok[sel]; same=prev_map(w,d,bw=0,hb=1); u=g_cdf(same,z); hist=torch.zeros(S,M,device=dev); v=torch.empty(S,w.A,w.H,T,device=dev); lvl=TAU.expand(S,T).contiguous(); g=torch.zeros(S,1,T,device=dev); D=int(w.delay.max())
    for i in range(w.A):
        j,h,good=w.new(i); good=good if backtest else good&(j>=w.i0); hist.scatter_add_(1,(u[:,j,h]*M).long().clamp(0,M-1),(ok[:,j,h]&good).float()/w.H)
        n=hist.sum(1,keepdim=True); F=(kap*(U+.5/M)+hist.cumsum(1))/(kap+n); r=torch.searchsorted(F.contiguous(),lvl).clamp(0,M-1); F1=F.gather(1,r); F0=torch.where(r>0,F.gather(1,(r-1).clamp(0)),0.); us=(r+((TAU-F0)/(F1-F0).clamp(1e-9)).clamp(0,1))/M
        t=i-D
        if eta>0 and t>=w.i0:
            m=ok[:,t].unsqueeze(-1).float(); q=m.sum(1); g=g+eta*torch.where(q>0,TAU-((z[:,t].unsqueeze(-1)<=v[:,t]).float()*m).sum(1)/q.clamp(1),0.).unsqueeze(1)
        v[:,i]=torch.sort(g_inv(G[i],us)+g,-1)[0]
    return v
PH={'d1-7':slice(0,7),'d8-28':slice(7,28),'d29-56':slice(28,56),'all':slice(0,56)}
def summary(P,I):
    """one row per phase from quantile loss P[S,56,T] and interval hits I[S,56,2]"""
    o={}; nm=lambda x,d:torch.nanmean(x,d)
    for k,s in PH.items():
        p,q=P[:,s],I[:,s]; c=nm(q,1); dv=(c-torch.tensor([.8,.95],device=dev)).abs(); av=nm(q.reshape(-1,2),0)
        o[k]=dict(PL=float(nm(p[...,3:12].mean(-1).flatten(),0)),TL=float(nm(p[...,[0,1,2,12,13,14]].mean(-1).flatten(),0)),e80=100*abs(float(av[0])-.8),e95=100*abs(float(av[1])-.95),s80=100*float(nm(dv[:,0],0)),s95=100*float(nm(dv[:,1],0)),low=100*float((c[:,0]<.7).float().mean()),c80=float(av[0]),c95=float(av[1]))
    return o
