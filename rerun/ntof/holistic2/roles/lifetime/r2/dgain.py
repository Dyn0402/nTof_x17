"""dgain.py -- gain of dedicated minus parasitic pulses against time since the flash, without a capture model.
Rate per proton (cosmics, 8Li subtracted) of the two pulse types in the same E x t bin: ln ratio = r + dg(t) * S(E,t), S = d ln n / d ln gain of the measured spectrum. 'shape': r free in every slice; 'rate+shape': one r. -> dgain.csv"""
from et import *
SL=np.array([12,14,16,18,20,22,25,28,32,37,43,50,60,79]); A8=11.3; rows=[]
def run(bars=range(8),E=(3.3,13.),lab='all',cosf=1.,comp=False,runs=None,quiet=False):
    ed=np.array([3.3,3.5,3.7,3.9,4.1,4.3,4.5,4.9,5.3,5.7,6.1,6.5,7.1,7.7,8.5,9.5,10.5,13]); ed=ed[(ed>=E[0]-1e-6)&(ed<=E[1]+1e-6)]; ed_=[prep(ed,(12,79),bars=bars,cls=(c,),runs=runs) for c in(1,0)]; b=[]; nb=len(list(bars))/8
    for c,d_ in zip((1,0),ed_):
        q=(QQ if runs is None else QQ[runs])[:,c].sum(); T=d_['T']; w=np.array([[ (T[:-1]>=a)&(T[1:]<=z)] for a,z in zip(SL[:-1],SL[1:])])[:,0]; N=d_['N']@w.T; dt=np.diff(SL); sh=np.maximum((d_['N'][:,30:].sum(1)-d_['cos']*37),1); sh=sh/sh[(ed[:-1]>=3.3-1e-6)&(ed[1:]<=7.71)].sum(); bg=(d_['cos']*cosf+d_['acc'])[:,None]*dt+A8*nb*d_['x8']*sh[:,None]*dt; b.append(((N-bg)/q,np.sqrt(N)/q))
    (a,ea),(p,ep)=b; y=np.log(a/p); ey=np.sqrt((ea/a)**2+(ep/p)**2); tot=a+p; lE=np.log(np.sqrt(ed[1:]*ed[:-1])); dens=np.log(tot/np.diff(ed)[:,None])
    S=np.stack([-(1+np.gradient(np.polyval(np.polyfit(lE,dens[:,i],4,w=1/np.maximum(ey[:,i],1e-3)),lE),lE)) for i in range(len(SL)-1)],1); n=len(SL)-1; tm=(SL[1:]+SL[:-1])/2
    # rate + shape: r common
    W=1/ey**2; out={}
    A=[];Y=[];E_=[]
    X=np.zeros((y.size,n+1)); X[:,0]=1
    for i in range(n): X[np.arange(y.shape[0])*n+i,1+i]=S[:,i]
    yy,ww=y.ravel(),W.ravel(); ok=np.isfinite(yy)&(ww>0); C=np.linalg.inv((X[ok]*ww[ok][:,None]).T@X[ok]); q=C@(X[ok]*ww[ok][:,None]).T@yy[ok]; out['g']=q[1:]; out['eg']=np.sqrt(np.diag(C))[1:]; out['chi']=((yy-X@q)[ok]**2*ww[ok]).sum(); out['ndf']=ok.sum()-n-1; out['C']=C[1:,1:]
    gs=[];es_=[];cs=0
    for i in range(n): x=np.stack([np.ones(len(lE)),S[:,i]],1); w=W[:,i]; c=np.linalg.inv((x*w[:,None]).T@x); v=c@(x*w[:,None]).T@y[:,i]; gs.append(v[1]); es_.append(c[1,1]**.5); cs+=((y[:,i]-x@v)**2*w).sum()
    out.update(s=np.array(gs),es=np.array(es_),chis=cs,tm=tm,r=np.array([np.average(y[:,i],weights=W[:,i]) for i in range(n)]),er=np.array([W[:,i].sum()**-.5 for i in range(n)]))
    k=tm>20; res=[]
    for nm,g,e_ in(('rate+shape',out['g'],None),('shape only',out['s'],out['es'])):
        for tr in(10.,30.):
            B=np.stack([np.ones(k.sum()),np.exp(-(tm[k]-20)/tr)],1); V=np.linalg.inv(out['C'][np.ix_(k,k)]) if e_ is None else np.diag(1/e_[k]**2); c=np.linalg.inv(B.T@V@B); v=c@B.T@V@g[k]; r=g[k]-B@v; res.append((nm,tr,v[1]*100,c[1,1]**.5*100,r@V@r,k.sum()-2)); rows.append(dict(sample=lab,method=nm,recovery=tr,dg20_pct=v[1]*100,err=c[1,1]**.5*100,chi2=r@V@r,ndf=k.sum()-2))
    if not quiet: print(lab,'chi2 %.0f/%d'%(out['chi'],out['ndf'])); print(pd.DataFrame(dict(t=tm,lnratio=out['r']*100,e=out['er']*100,g_rs=out['g']*100,eg=out['eg']*100,g_shape=out['s']*100,es=out['es']*100)).round(2).to_string())
    for x in res: print(f'   {lab} {x[0]}, recovery {x[1]:.0f} ms: ded - par gain at 20 ms {x[2]:+.2f} +- {x[3]:.2f} %  chi2 {x[4]:.1f}/{x[5]}')
    return out
if __name__=='__main__':
    run(); run(cosf=1.02,lab='cosmics +2 %',quiet=True); run(E=(3.3,7.71),lab='3.3-7.7',quiet=True)
    for a in range(4): run(bars=(2*a,2*a+1),lab='arm '+'ABCD'[a],quiet=True)
    for p in(0,1): run(runs=RUN%2==p,lab=('even','odd')[p],quiet=True)
    print('mean charge',QQ.sum(0)/NB.sum(0)); pd.DataFrame(rows).to_csv('dgain.csv',index=False)
