
import sys,json,time,torch,numpy as np
sys.path.insert(0,'/content/work'); from common import *
CR=[]; COUNT=('taxi','bike','divvy','cabi','subway','pedestrian','road'); NONNEG=('taxi','bike','wiki','load','divvy','cabi','npm','subway','pedestrian','road','cran'); dev='cuda'; ICDF=torch.distributions.Normal(torch.tensor(0.,device=dev),torch.tensor(1.,device=dev)).icdf
TAU=torch.tensor([.01,.025,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.975,.99],device=dev); Q9=torch.arange(1,10,device=dev)/10.
NS=ICDF(TAU); KN=ICDF(Q9); T=len(TAU); M=400; U=(torch.arange(M,device=dev)+.5)/M; B=20.
def ctx_scale(y,p,k):
    c=CFG[p]; launch,_=origins(p); x=y[:,launch[k]-c['L0']:launch[k]]
    return np.maximum(np.nan_to_num(np.nanmean(np.abs(x[:,c['m']:]-x[:,:-c['m']]),1)),1e-3)
def knots(q,sc): return q+1e-3*sc.view(-1,1,1,1)*torch.arange(9,device=dev)
def jfloor(q):
    m=q[...,4:5]; f=m+(Q9-.5); return torch.where(Q9>.5,torch.maximum(q,f),torch.where(Q9<.5,torch.minimum(q,f),q))
def to_z(y,q):
    """normal-score coordinate: z=Phi^-1(level at which the forecast quantile function equals y); Gaussian tails outside [q10,q90]"""
    y=y.unsqueeze(-1); j=(y>q).sum(-1,keepdim=True).clamp(1,8); a,b=q.gather(-1,j-1),q.gather(-1,j)
    mid=KN[j-1]+(KN[j]-KN[j-1])*(y-a)/(b-a); m=q[...,4:5]; lo=KN[0]*(m-y)/(m-q[...,:1]); hi=KN[8]*(y-m)/(q[...,8:9]-m)
    return torch.where(y<q[...,:1],lo,torch.where(y>q[...,8:9],hi,mid)).squeeze(-1)
def from_z(v,q):
    j=torch.searchsorted(KN,v.contiguous()).clamp(1,8); a,b=q.gather(-1,j-1),q.gather(-1,j)
    mid=a+(b-a)*(v-KN[j-1])/(KN[j]-KN[j-1]); m=q[...,4:5]; lo=m+(q[...,:1]-m)*v/KN[0]; hi=m+(q[...,8:9]-m)*v/KN[8]
    return torch.where(v<KN[0],lo,torch.where(v>KN[8],hi,mid))
class Win:
    def __init__(s,p,k,fc,y):
        c=CFG[p]; launch,ages=origins(p); s.p,s.k,s.ages,s.c=p,k,ages,c; o=launch[k]+ages*c['step']; s.i0=int(-ages[0])
        s.Y=torch.tensor(np.stack([y[:,i:i+c['H']] for i in o],1),device=dev); s.ok=~torch.isnan(s.Y); s.delay=np.ceil(np.arange(1,c['H']+1)/c['step']).astype(int)
        s.q=knots(torch.tensor(fc[k].transpose(1,0,2,3),device=dev),torch.tensor(ctx_scale(y,p,k),device=dev,dtype=torch.float32)); s.yj=torch.nan_to_num(s.Y)
        if p in COUNT:
            g=torch.Generator(device=dev).manual_seed(k); s.yj=s.yj+torch.rand(s.yj.shape,device=dev,generator=g)-.5; s.q=jfloor(s.q)
        s.z=to_z(s.yj,s.q).clamp(-B,B); s.S,s.A,s.H=s.z.shape
        a=launch[k]; b=a+(AMAX-1)*c['step']+c['H']; d=np.nanmean(np.abs(y[:,a:b]-y[:,a-c['m']:b-c['m']]),1); s.sc=torch.tensor(np.where(d>1e-6,d,np.nan),device=dev,dtype=torch.float32)
    def new(s,i):
        j=torch.tensor(i-s.delay,device=dev); return j.clamp(0),torch.arange(s.H,device=dev),j>=0
def raw(w,sel): return NS.expand(len(sel),w.A,w.H,T)
def mature_map(w,donors,lo=28):
    """previous-window donors at mature ages only: horizon specific, no age matching"""
    z=torch.where(w.ok,w.z,torch.nan)[donors][:,w.i0+lo:]; o=torch.empty(w.H,M,device=dev)
    for h in range(w.H): v=z[:,:,h].flatten(); v=torch.sort(v[~torch.isnan(v)])[0]; p=U*(len(v)-1); l=p.long(); o[h]=v[l]+(p-l)*(v[(l+1).clamp(max=len(v)-1)]-v[l])
    return o.expand(w.A,w.H,M)
def prev_map(w,donors,bw=3,hb=1):
    """previous-window donors matched on age"""
    z=torch.where(w.ok,w.z,torch.nan)[donors]; A=w.A; o=torch.empty(A,w.H,M,device=dev); I=torch.arange(A,device=dev).view(-1,1)+torch.arange(-bw,bw+1,device=dev); g=(I>=0)&(I<A)
    for h in range(w.H):
        v=torch.cat([torch.where(g,z[:,I.clamp(0,A-1),x],torch.nan).permute(1,0,2).reshape(A,-1) for x in range(max(0,h-hb),min(w.H,h+hb+1))],1)
        v=torch.sort(v,1)[0]; n=(~torch.isnan(v)).sum(1,keepdim=True); p=U*(n-1).clamp(0); l=p.long(); a=v.gather(1,l); o[:,h]=a+(p-l)*(v.gather(1,torch.minimum(l+1,(n-1).clamp(0)))-a)
    return o
def donor_conc(w,donors,R,hb=1,prev=None,prev_days=0):
    """vectorised donor_conc_slow: one sort per horizon"""
    z=torch.where(w.ok,w.z,torch.nan)[donors]; N,A,H=z.shape; out=torch.empty(A,H,M,device=dev); zp=None if prev is None else torch.where(prev.ok,prev.z,torch.nan)[donors]
    I=torch.arange(A,device=dev).view(-1,1); lag=torch.arange(R,device=dev).view(1,-1)
    for h in range(H):
        parts=[]
        for g in range(max(0,h-hb),min(H,h+hb+1)):
            j=I-lag-1; ok=(j>=0)&(j<=I-int(w.delay[g])); x=z[:,j.clamp(0),g]; parts.append(torch.where(ok,x,torch.nan).permute(1,0,2).reshape(A,-1))
            if zp is not None:
                n=I.clamp(max=R); x=zp[:,-prev_days:,g].flip(1); use=torch.arange(prev_days,device=dev).view(1,-1)<(prev_days-n)       # most recent first
                parts.append(torch.where(use.unsqueeze(1),x.unsqueeze(0),torch.nan).reshape(A,-1))
        v=torch.sort(torch.cat(parts,1),1)[0]; n=(~torch.isnan(v)).sum(1,keepdim=True); p=U*(n-1).clamp(0); lo=p.floor().long(); hi=torch.minimum(lo+1,(n-1).clamp(0)); a,b=v.gather(1,lo),v.gather(1,hi)
        out[:,h]=torch.where(n>=20,a+(p-lo)*(b-a),ICDF(U))
    return out
def g_cdf(G,z): # u=G(z); G:[A,H,M] increasing, z:[S,A,H]; mid-rank for ties
    x=z.permute(1,2,0).contiguous(); G=G.contiguous()
    return ((torch.searchsorted(G,x)+torch.searchsorted(G,x,right=True))/2/M).clamp(.5/M,1-.5/M).permute(2,0,1)

def g_inv(G,u): # G:[H,M], u:[S,T] -> [S,H,T]
    S=u.shape[0]; t=(u*M-.5).clamp(0,M-1); j=t.long().clamp(0,M-2); f=t-j
    return ((1-f)*G[:,j.flatten()].view(-1,S,T)+f*G[:,(j+1).flatten()].view(-1,S,T)).permute(1,0,2)
def ours(w,sel,G,kap,eta,backtest=True):
    """donor map G + Dirichlet-process shrinkage towards the series' own scores (kap in days) + delayed tracker (eta)"""
    S=len(sel); z,ok=w.z[sel],w.ok[sel]; v=torch.empty(S,w.A,w.H,T,device=dev); u=g_cdf(G,z); hist=torch.zeros(S,M,device=dev); g=torch.zeros(S,1,T,device=dev); D=int(w.delay.max()); lvl=TAU.expand(S,T).contiguous()
    for i in range(w.A):
        j,h,good=w.new(i); good=good if backtest else good&(j>=w.i0)
        hist.scatter_add_(1,(u[:,j,h]*M).long().clamp(0,M-1),(ok[:,j,h]&good).float()/w.H); t=i-D
        if eta>0 and t>=w.i0:
            m=ok[:,t].unsqueeze(-1).float(); n=m.sum(1); g=g+eta*torch.where(n>0,TAU-((z[:,t].unsqueeze(-1)<=v[:,t]).float()*m).sum(1)/n.clamp(1),0.).unsqueeze(1)
        if np.isinf(kap): us=lvl
        else:
            n=hist.sum(1,keepdim=True); F=(kap*(U+.5/M)+hist.cumsum(1))/(kap+n); r=torch.searchsorted(F.contiguous(),lvl).clamp(0,M-1); F1=F.gather(1,r); F0=torch.where(r>0,F.gather(1,(r-1).clamp(0)),0.); us=(r+((TAU-F0)/(F1-F0).clamp(1e-9)).clamp(0,1))/M
        x=g_inv(G[i],us)+g; CR.append(float((x.diff(dim=-1)<-1e-6).any(-1).float().mean())); v[:,i]=torch.sort(x,-1)[0]
    return v
def local(w,sel,kind,par,backtest=True):
    """per-series baselines on the same scores: 'split' (par=forgetting; <1 is NexCP), 'aci', 'pid'"""
    S=len(sel); z,ok=w.z[sel],w.ok[sel]; v=torch.empty(S,w.A,w.H,T,device=dev); D=int(w.delay.max()); lam=par if kind=='split' else 1.
    lev=TAU.expand(S,T).clone(); g=torch.zeros(S,T,device=dev); Is=torch.zeros(S,T,device=dev); Z=torch.empty(S,w.A*w.H,device=dev); age=torch.zeros(w.A*w.H,device=dev); c=0
    for i in range(w.A):
        j,h,good=w.new(i); good=good if backtest else good&(j>=w.i0); r=int(good.sum())
        if r: Z[:,c:c+r]=torch.where(ok[:,j,h],z[:,j,h],1e6)[:,good]; age[c:c+r]=i; c+=r
        t=i-D
        if t>=w.i0:
            m=ok[:,t].unsqueeze(-1).float(); n=m.sum(1); e=torch.where(n>0,TAU-((z[:,t].unsqueeze(-1)<=v[:,t]).float()*m).sum(1)/n.clamp(1),0.)
            if kind=='aci': lev=lev+par*e
            if kind=='pid': g=g+par*e; Is=Is+e
        if kind=='pid': x=NS+g+par*torch.tan((Is/(10*np.log(max(i-w.i0,1)+2))).clamp(-1.4,1.4))
        elif c==0: x=NS.expand(S,T)
        else:
            s,o=Z[:,:c].sort(1); q=(lam**(i-age[:c])).expand(S,c).gather(1,o)*(s<1e5); n=q.sum(1,keepdim=True); cnt=(s<1e5).sum(1,keepdim=True); F=q.cumsum(1)/n.clamp(1e-9)
            L=lev+torch.where(TAU>.5,1.,-1.)*(TAU!=.5)*.5/cnt.clamp(1); k=torch.searchsorted(F.contiguous(),L.clamp(1e-4,1).contiguous()-1e-6); x=s.gather(1,torch.minimum(k.clamp(0,c-1),(cnt-1).clamp(0))); x=torch.where(cnt>0,x,NS)
            if kind=='aci': x=x+(lev-1).clamp(0)*10-(-lev).clamp(0)*10
        v[:,i]=torch.sort(x,-1)[0].unsqueeze(1).expand(S,w.H,T)
    return v
def score(w,sel,v):
    """per series x origin: scaled quantile loss at each level, share of outcomes below each quantile, share inside the 80% and 95% interval, their scaled widths"""
    x=from_z(v[:,w.i0:],w.q[sel][:,w.i0:]); y=torch.nan_to_num(w.Y[sel][:,w.i0:]).unsqueeze(-1); yr=w.yj[sel][:,w.i0:].unsqueeze(-1); m=w.ok[sel][:,w.i0:].unsqueeze(-1).float(); n=m.sum(2); sc=w.sc[sel].view(-1,1,1)
    av=lambda a:torch.where(n>0,(a*m).sum(2)/n.clamp(1),torch.nan); hit=(yr<=x).float(); lo,hi=torch.tensor([3,1],device=dev),torch.tensor([11,13],device=dev)
    ins=((yr>=x[...,lo])&(yr<=x[...,hi])).float(); f=torch.floor(x+.5) if w.p in COUNT else x; f=f.clamp(0) if w.p in NONNEG else f; d=y-f
    return av(2*torch.maximum(TAU*d,(TAU-1)*d))/sc,av(hit),av(ins),av(f[...,hi]-f[...,lo])/sc
FOLDS=5
def folds(S): return np.random.default_rng(1).permutation(S)%FOLDS
