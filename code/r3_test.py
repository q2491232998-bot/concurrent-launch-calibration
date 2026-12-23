
"""summary table and two-way block bootstrap (weeks within launch windows x series; draws shared by all models of a panel)"""
import numpy as np,pandas as pd,glob,os,json,torch,sys,warnings; warnings.simplefilter('ignore')
W='/content/work'; dev='cuda'; B=1000; TAIL=[0,1,2,12,13,14]; res=sys.argv[1] if len(sys.argv)>1 else 'res3'; F={}
for f in glob.glob(f'{W}/{res}/*.npz'):
    m,p=os.path.basename(f)[:-4].split('_')[:2]; z=np.load(f)
    for k in z.files: F.setdefault((p,m),{}).setdefault(k.split('|')[0],{})[k[-1]]=z[k]
panels=list(dict.fromkeys(k[0] for k in F)); names=list(dict.fromkeys(n for v in F.values() for n in v)); names=[n for n in names if all(n in v for v in F.values())]; g=torch.Generator(device=dev).manual_seed(0); rows=[]; BS={}
def blocks(x):  # W,S,56,D -> sums and counts per week
    t=torch.tensor(x.astype('float32'),device=dev); ok=~torch.isnan(t); t=torch.nan_to_num(t); w,s,_,d=t.shape; return t.view(w,s,8,7,d).sum(3),ok.view(w,s,8,7,d).float().sum(3)
def stats(sm,ct,Ls,Lc,c,r):
    """same statistics as the loop version, for a batch of replicates: c[b,W,8] week counts, r[b,S] series counts"""
    t=torch.tensor([.8,.95],device=dev); a=torch.einsum('wskd,bwk->bwsd',sm,c); n=torch.einsum('wskd,bwk->bwsd',ct,c); av=(torch.einsum('bwsd,bs->bwd',a,r)/torch.einsum('bwsd,bs->bwd',n,r)-t).abs().mean((1,2))
    ok=(n>0).float(); q=a/n.clamp(1e-9); wt=lambda x,o:torch.einsum('bwsd,bs->bwd',torch.nan_to_num(x)*o,r)/torch.einsum('bwsd,bs->bwd',o,r)
    se=wt((q-t).abs(),ok).mean((1,2)); lw=wt((q<.7).float(),ok)[...,0].mean(1); l=torch.einsum('wskd,bwk->bwsd',Ls,c); m=torch.einsum('wskd,bwk->bwsd',Lc,c); L=wt(l/m.clamp(1e-9),(m>0).float()).mean(1); return torch.stack([100*av,100*se,L[:,0],L[:,1],100*lw],1)
for phase,wks in (('all',list(range(8))),('d1-7',[0])):
    for p in panels:
        ms=[m for q,m in F if q==p]; nW,S=F[(p,ms[0])]['Raw']['I'].shape[:2]; k=len(wks); base=torch.zeros(1,nW,8,device=dev); base[...,wks]=1
        cw=torch.zeros(B,nW,8,device=dev).scatter_add_(2,torch.randint(0,k,(B,nW,k),device=dev,generator=g),torch.ones(B,nW,k,device=dev)); cw=torch.cat([base,cw]); rs=torch.cat([torch.ones(1,S,device=dev),torch.zeros(B,S,device=dev).scatter_add_(1,torch.randint(0,S,(B,S),device=dev,generator=g),torch.ones(B,S,device=dev))])
        for m in ms:
            for n in names:
                d=F[(p,m)][n]; sm,ct=blocks(d['I']); P=d['P'].astype('float32'); L=np.stack([P[...,3:12].mean(-1),P[...,TAIL].mean(-1)],-1); ls,lc=blocks(L); BS[(phase,p,m,n)]=torch.cat([stats(sm,ct,ls,lc,x,y) for x,y in zip(cw.split(64),rs.split(64))]).cpu().numpy()
C=['avg','ser','PL','TL','low']
def agg(phase,n,ps): 
    x=[]
    for p in ps:
        for m in [m for q,m in F if q==p]: a,r=BS[(phase,p,m,n)],BS[(phase,p,m,'Raw')]; x.append(np.stack([a[:,0],a[:,1],100*(a[:,2]/r[:,2]-1),100*(a[:,3]/r[:,3]-1),a[:,4]],1))
    return np.mean(x,0)
R=[]
for phase in ('d1-7','all'):
    for sc,ps in [('ALL',panels)]+[(p,[p]) for p in panels]:
        pr=agg(phase,'Proposed',ps)
        for n in names:
            a=agg(phase,n,ps); d=pr-a; r=dict(phase=phase,scope=sc,method=n)
            for i,c in enumerate(['avg','ser','dPL','dTL','low']): r[c]=a[0,i]; r[c+'_lo'],r[c+'_hi']=a[0,i]+np.percentile(a[1:,i]-a[1:,i].mean(),[2.5,97.5]); r['d_'+c]=d[0,i]; r['d_'+c+'_lo'],r['d_'+c+'_hi']=d[0,i]+np.percentile(d[1:,i]-d[1:,i].mean(),[2.5,97.5])   # centred: resampling noise inflates absolute deviations
            R.append(r)
R=pd.DataFrame(R); R.to_csv(f'{W}/{res}/boot3.csv',index=False); print('DONE',len(F),'combinations',len(names),'methods',flush=True)

# ---------- pre-registered hypotheses of round 3 ----------
def pair(x,y_,col,ps=panels): d=agg('all',x,ps)[:,col]-agg('all',y_,ps)[:,col]; q=np.percentile(d[1:]-d[1:].mean(),[2.5,97.5]); return d[0],d[0]+q[0],d[0]+q[1]
HY=[('H1','Staggered','Aligned',0,0.),('H2a','Mature + tracker','Aligned + TQA-E',0,0.),('H2b','Mature + tracker','Proposed',0,.3),('H3','Mature + tracker','Mature',1,0.)]; out=[]
for t,x,y_,col,lim in HY:
    e,lo,hi=pair(x,y_,col); out.append(dict(hypothesis=t,first=x,second=y_,measure=C[col],scope='ALL',diff=e,lo=lo,hi=hi,limit=lim,confirmed=bool(hi<lim)))
    for p in panels: e,lo,hi=pair(x,y_,col,[p]); out.append(dict(hypothesis=t,first=x,second=y_,measure=C[col],scope=p,diff=e,lo=lo,hi=hi,limit=lim,confirmed=None))
o=pd.DataFrame(out); o.to_csv(f'{W}/{res}/hypotheses.csv',index=False); print(o.round(3).to_string(),flush=True)
