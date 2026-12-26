"""short2.py -- half-lives of 28Al, ~10 s and 8Li activities, own regression, for MANY samples and models (is the quoted one a selected one?) -> short2.csv"""
import numpy as np,glob,pandas as pd,sys
L='../lifetime/sing/'; EP=np.array([.6,.8,1.,1.3,1.6,2.,2.5,3.,3.5,4.5,6.,8.,13.,30.]); EW=np.array([.11,.15,.2,.3,.4,.5,.7,1.,1.5,3.])
pl=[np.load(f) for f in sorted(glob.glob(L+'pulses_*.npz'))]; t=np.concatenate([p['t'] for p in pl]); q=np.concatenate([p['q'] for p in pl]); o=np.argsort(t); t,q=t[o],q[o]; sp=np.array(sorted((float(p['t0']),float(p['t1'])) for p in pl))
W=[]
for f in sorted(glob.glob(L+'2*.npz')):
    z=np.load(f); r=int(f[-10:-4]); k=z['t']>1e6; W.append((np.full(k.sum(),r),z['t'][k],z['SP'][k].sum(1),z['SW'][k].sum(1),z['nt'][k]))
run,tw,SP,SW,nt=[np.concatenate(x) for x in zip(*W)]
cov=lambda D:(np.minimum(sp[None,:,1],tw[:,None])-np.clip(sp[None,:,0],tw[:,None]-D,None)).clip(0).sum(1)/D
def ix(tau):
    A=np.zeros(len(t)); a=0; l=t[0]
    for i in range(len(t)): a=a*np.exp(-(t[i]-l)/tau)+q[i]; l=t[i]; A[i]=a
    j=np.searchsorted(t,tw-.3)-1; return np.where(j>=0,A[np.maximum(j,0)]*np.exp(-np.minimum((tw-t[np.maximum(j,0)])/tau,600)),0)
C={}; I=lambda x:C.setdefault(round(x,4),ix(x)); base=(nt<=12)
def reg(y,k,taus,ng=30):
    u,G,c=np.unique(run[k],return_inverse=True,return_counts=True); G=np.where(c[G]>=ng,G,len(u)); _,G=np.unique(G,return_inverse=True); X=np.stack([I(x)[k] for x in taus],1)*.08; y=y[k].astype(float); n=G.max()+1; w=np.maximum(np.bincount(G,y)/np.bincount(G),1e-2)[G]
    for _ in range(12):
        s=np.bincount(G,1/w,n); m=lambda v:np.bincount(G,v/w,n)/s; Xd=X-np.stack([m(X[:,i]) for i in range(X.shape[1])],1)[G]; ym=m(y); b=np.linalg.pinv((Xd/w[:,None]).T@Xd)@((Xd/w[:,None]).T@(y-ym[G])); w=np.maximum(ym[G]+Xd@b,1e-2)
    c2=((y-w)**2/w).sum()/(len(y)-n-len(taus)); return b,np.sqrt(np.diag(np.linalg.pinv((Xd/w[:,None]).T@Xd))*max(c2,1)),2*(w-y+np.where(y>0,y*np.log(np.maximum(y,1)/w),0)).sum(),c2
def half(y,k,fix,gr):
    d=np.array([reg(y,k,[g]+fix)[2] for g in gr]); c=max(reg(y,k,[gr[d.argmin()]]+fix)[3],1); d/=c; i=int(np.clip(d.argmin(),2,len(gr)-3)); p=np.polyfit(np.log(gr[i-2:i+3]),d[i-2:i+3],2); m=np.exp(-p[1]/2/p[0]); d0=reg(y,k,fix)[2]/c if fix else np.nan; return m*np.log(2),m/p[0]**.5*np.log(2) if p[0]>0 else np.nan,(max(d0-d.min(),0))**.5
Pb=lambda a,b:SP[:,(EP[:-1]>=a-.01)&(EP[1:]<=b+.01)].sum(1); Wb=lambda a,b:SW[:,(EW[:-1]>=a-.001)&(EW[1:]<=b+.001)].sum(1)
if __name__=='__main__':
    k=base&(cov(3000.)>.8); print('windows',k.sum()); ln=np.log(2); T8,T16,Mg,Sl=1.21,10.286,9.44*60/ln,114*60/ln; R=[]
    g=np.geomspace(90,450,13)
    for nm,y in(('plastic 1-1.6',Pb(1,1.6)),('plastic 1.3-2',Pb(1.3,2)),('plastic 1.3-2.5',Pb(1.3,2.5)),('plastic 1.6-2.5',Pb(1.6,2.5)),('plastic 1-3',Pb(1,3)),('plastic .6-1',Pb(.6,1)),('walls 1-3',Wb(1,3)),('walls .7-1.5',Wb(.7,1.5)),('walls .11-3',Wb(.11,3)),('walls .11-.5',Wb(.11,.5))):
        a=half(y,k,[T8,T16],g); b=half(y,k,[T8,T16,Mg],g); c=half(y,k,[T8,T16,Mg,Sl],g); R.append(dict(what='28Al',sample=nm,alone=a[0]/60,ea=a[1]/60,Mg=b[0]/60,eMg=b[1]/60,Mg_slow=c[0]/60,ec=c[1]/60,sig=c[2]))
    print(pd.DataFrame(R).round(2).to_string()); k2=base&(cov(300.)>.8); print('windows short',k2.sum()); Al=194.33; Q=[]
    g=np.geomspace(2.5,45,11)
    for nm,y in(('walls .11-3',Wb(.11,3)),('walls .11-.5',Wb(.11,.5)),('walls .5-1.5',Wb(.5,1.5)),('walls 1.5-3',Wb(1.5,3)),('plastic .6-1.6',Pb(.6,1.6)),('plastic 1.6-3',Pb(1.6,3)),('plastic 3-8',Pb(3,8)),('plastic .6-8',Pb(.6,8))): a=half(y,k2,[T8,Al,Mg],g); b,e,_,_=reg(y,k2,[T16,T8,Al,Mg]); Q.append(dict(what='10 s',sample=nm,half=a[0],e=a[1],sig=a[2],A=b[0],eA=e[0]))
    g=np.geomspace(.35,5,11); trig=nt
    for nm,y in(('triggers',trig),('plastic 3-8',Pb(3,8)),('plastic 3-4.5',Pb(3,4.5)),('plastic 4.5-8',Pb(4.5,8)),('plastic 2.5-6',Pb(2.5,6)),('plastic 1.6-3',Pb(1.6,3)),('walls .11-3',Wb(.11,3)),('walls 1.5-3',Wb(1.5,3))): a=half(y,k2,[T16,Al],g); b,e,_,_=reg(y,k2,[T8,T16,Al]); Q.append(dict(what='8Li',sample=nm,half=a[0],e=a[1],sig=a[2],A=b[0],eA=e[0]))
    print(pd.DataFrame(Q).round(2).to_string()); pd.concat([pd.DataFrame(R),pd.DataFrame(Q)]).to_csv('short2.csv',index=False)
