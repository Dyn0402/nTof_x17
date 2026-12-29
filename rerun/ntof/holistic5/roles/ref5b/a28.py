"""a28.py -- own 28Al fit: Poisson regression of counts in windows without protons (79.3 ms, 8 bars). -> a28.csv, a28bar.csv, a28spec.csv"""
import numpy as np,pandas as pd
z=np.load('ext.npz'); run,t,first,H,on,S,EB=[z[k] for k in('run','t','first','H','on','S','EB')]; LIVE=(7.95e7-2e5)/1e9
k=(t>1e6)&(run>=224540); run,t,first,H,on=[x[k] for x in(run,t,first,H,on)]
n=H.sum((1,2)); print('windows',len(t),'in beam runs',on.sum(),'flash-like >60 pulses:',(n>60).sum()); ok=(n<130)&~((run>=224588)&(run<=224596))&~np.isin(run,(224622,224627,224658)); print('cut windows (not source runs)',((n>=130)&~((run>=224588)&(run<=224596))).sum(),'of them in beam',((n>=130)&on).sum())
import os
if os.path.exists('src.npz') and not os.environ.get('NOSRC'): S=np.concatenate([S,np.load('src.npz')['S']]); S=S[np.argsort(S[:,0])]
tq,q=S[:,0],S[:,1]; ll=np.log(2)
gaps=np.r_[1e9,np.diff(tq)]; print('gaps >150 s in the source list',(gaps>150).sum(),' total hours missing between runs (150 s-2 h)',(gaps[(gaps>150)&(gaps<7200)]).sum()/3600)
st=np.maximum.accumulate(np.where(gaps>150,np.arange(len(tq)),0)); cov=lambda T:(T-tq[st[np.maximum(np.searchsorted(tq,T-.3)-1,0)]])
def idx(tau,qq=q):
    s=np.empty(len(tq)); v=0.; l=tq[0]
    for i in range(len(tq)): v=v*np.exp(-(tq[i]-l)/tau)+qq[i]; l=tq[i]; s[i]=v
    j=np.searchsorted(tq,t-.3)-1; return np.where(j>=0,s[np.maximum(j,0)]*np.exp(-np.minimum((t-tq[np.maximum(j,0)])/tau,700)),0.)
T=dict(Li=.839/ll,N=7.13/ll,Al=2.245*60/ll,Mg=9.458*60/ll,Mn=2.579*3600/ll,Na=14.96*3600/ll); I={a:idx(b)/b for a,b in T.items()}   # rate of decays per s for 1 atom per 7e12
def fit(y,X,G,n=12):
    u,g=np.unique(G,return_inverse=True); A=np.zeros((len(y),X.shape[1]+len(u))); A[:,:X.shape[1]]=X; A[np.arange(len(y)),X.shape[1]+g]=1; A*=LIVE; m=np.full(len(y),max(y.mean(),.01))
    for _ in range(n): W=A/m[:,None]; C=np.linalg.pinv(W.T@A); b=C@(W.T@y); m=np.maximum(A@b,.003)
    dev=2*(m-y+np.where(y>0,y*np.log(np.maximum(y,1e-9)/m),0)).sum(); return b,np.sqrt(np.diag(C)),dev
def Y(a,b,bars=slice(None),kk=None): i,j=np.searchsorted(EB,[a-1e-6,b-1e-6]); return H[:,bars,i:j].sum((1,2)).astype(float)
tb=S[S[:,1]>.1,0]; j_=np.searchsorted(tb,t-.3)-1; last=np.where(j_>=0,t-tb[np.maximum(j_,0)],1e9)
one=np.ones(len(t),int); C=cov(t); inn=ok&on&(C>900)&(last<40); 
SEL={'all':(ok,one,('Li','N','Al','Mg','Mn')),'all, Na':(ok,one,('Li','N','Al','Mg','Mn','Na')),'all, no Mg':(ok,one,('Li','N','Al','Mn')),
 'in beam >15 min covered, 1 const':(inn,one,('Li','N','Al','Mg')),'same, const per run':(inn,run,('Li','N','Al')),'stops only (<1 h after beam)':(ok&(last<7200)&(last>8),one,('Al','Mg','Mn'))}
if __name__=='__main__':
    R=[]
    for lab,(s,G,c) in SEL.items():
        for a,b in((1,4.5),(.6,1),(1,1.3),(1.3,1.6),(1.6,2),(2,3)):
            X=np.stack([I[x] for x in c],1)[s]; p,e,d=fit(Y(a,b)[s],X,G[s]); m=c.index('Al'); R.append(dict(sel=lab,E=f'{a}-{b}',nw=s.sum(),Al=p[m],e=e[m],Mg=p[c.index('Mg')] if 'Mg' in c else np.nan,eMg=e[c.index('Mg')] if 'Mg' in c else np.nan,Mn=p[c.index('Mn')] if 'Mn' in c else np.nan,dev=d))
    R=pd.DataFrame(R); R.to_csv('a28.csv',index=False); print(R.round(1).to_string())
    # half-life free
    for lab in('all','same, const per run'):
        s,G,c=SEL[lab]; Dv=[]; Ts=np.array([1.2,1.5,1.8,2.0,2.245,2.5,2.8,3.2,3.8,5])
        for th in Ts: x=idx(th*60/ll)/(th*60/ll); X=np.stack([I[a] if a!='Al' else x for a in c],1)[s]; p,e,d=fit(Y(1,2.5)[s],X,G[s]); Dv.append(d)
        Dv=np.array(Dv)-min(Dv); print(lab,'half-life scan',dict(zip(Ts,Dv.round(1))))
    # per bar
    B=[a+b for a in'ABCD' for b in'12']; s,G,c=SEL['all']; X=np.stack([I[x] for x in c],1)[s]; O=[]
    for i,b in enumerate(B):
        for lo,hi in((1,4.5),(1,1.4)): p,e,d=fit(Y(lo,hi,slice(i,i+1))[s],X,G[s]); O.append(dict(bar=b,E=f'{lo}-{hi}',Al=p[2],e=e[2]))
    O=pd.DataFrame(O); O.to_csv('a28bar.csv',index=False); print(O.pivot(index='bar',columns='E',values=['Al','e']).round(1).to_string())
    S_=[]
    for a,b in zip(np.arange(.5,3,.1),np.arange(.6,3.1,.1)): p,e,d=fit(Y(a,b)[s],X,G[s]); S_.append((a,b,p[2],e[2]))
    pd.DataFrame(S_,columns=['a','b','Al','e']).to_csv('a28spec.csv',index=False); print('counts .5-.6...:',[f'{x[2]:.0f}+-{x[3]:.0f}' for x in S_])
    from numpy import array
    # beam stops, no index of steady kinds: rate against time since the last pulse minus the level at 40-120 min, against 28Al index
    ch=Y(1,2.5)*(n<1e9); 
    for cut in(50,60,70,130): 
        g=(n<cut)&~((run>=224588)&(run<=224596))&~np.isin(run,(224622,224627,224658)); X=np.stack([I[x] for x in('Li','N','Al','Mg','Mn')],1)[g]; p,e,dd=fit(Y(1,4.5)[g],X,one[g]); print('cut on pulses >.5 MeV',cut,g.sum(),'28Al 1-4.5: %.0f +- %.0f'%(p[2],e[2]),'in beam kept %.3f'%((g&on).sum()/on.sum()))
