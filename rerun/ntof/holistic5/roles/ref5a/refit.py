"""refit.py -- both corrections (decays out of Geant4, 12B + level from 52-79 ms instead of 32-79) in the early comparison; then falls and joint fits."""
src=open('joint.py').read().split("for q,qn in")[0]; exec(src); K=dict(none=.84,B4C=.83,**{'3He':.97}); ZP=np.load(H3+'ref3/room2/r_224570.npz'); u,v_=np.searchsorted(ZP['TE'],[L0,L1]); mm=mnew()
S={'low':((1,2.5),2.80,.24,(0,6),('soft','step')),'hard':((3,7),3.71,.05,(8,24),('hard',))}; Xc={s:{k:(a[X[s]['kind']!=3] if hasattr(a,'__len__') and len(a)==len(X[s]['ms']) else a) for k,a in X[s].items()} for s in X}
import copy; X0=X
for win,(E_,b12,lev,(u0,u1),ks) in S.items():
    res={}
    for corr in(0,1):
        X=Xc if corr else X0; O_={p:split(p,1.) for p in PERS}; Ed={}
        for s in('E_none','E_3He'):
            X['tmp']=X[s]; o=split('tmp',1.); Ed[s]=[sum(o[k][i] for k in ks).sum((0,1)) for i in(0,1)]
        X_={}
        for p in PERS:
            a=[D(p,k) for k in ks]; d=sum(x[0] for x in a); v=sum(x[1] for x in a); e,ve=Ed['E_3He' if p=='3He' else 'E_none']; l=sum(np.diff(np.interp(mm(np.array(E_,float),b,'prod'),ZP['AE'],np.r_[0,np.cumsum(ZP['H_'+b][u:v_].sum(0))]))[0]/float(ZP['Q_'+b[0]]) for b in BARS)
            dt=np.diff(T); ee=np.array([ex(x,y) for x,y in zip(T[:-1],T[1:])]); old=F[p]*ee*l/ex(ZP['TE'][u],ZP['TE'][v_]); new=F[p]*ee*29.14*b12+lev*dt
            if corr: d=d+old-new
            g=[sum(O_[p][k][i] for k in ks).sum(1) for i in(0,1)]; X_[p]=(d,v,e,ve,g[0]*K[p],g[1]*K[p]**2)
            r=d/(g[0].sum(0)*K[p]+e); rr=lambda x:np.r_[d[x].sum()/(g[0].sum(0)*K[p]+e)[x].sum()]; print(win,'corrected' if corr else 'as slow  ',p,'data/G4',r.round(2),'fall 14-20 / 5-7: %.2f'%(r[8]/r[4]),'' if not corr else f'old sub {old[8]:.1f} new {new[8]:.1f} of {d[8]+new[8]:.1f}')
        for q,qn in((slice(3,9),'3.6-20'),(slice(0,9),'1-20')):
            for sh in(0,1):
                for m,n in(('W common',1),('W per target',3)):
                    r=min((minimize(chi,[1.6,2.,1.6]+[s]*n,args=(m,sh,q),method='Nelder-Mead',options=dict(maxiter=8000,fatol=1e-5,xatol=1e-5)) for s in(.6,-.3)),key=lambda r:r.fun); print(f'   {qn:7} beam {sh} {m:13} chi2 {r.fun:6.1f} / {3*(q.stop-q.start)-3-n}',r.x.round(2))
