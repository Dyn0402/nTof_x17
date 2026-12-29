"""s4.py -- which quantity fixes the bend? Joint fit of both scans, 2-11 ms, same rates per proton. Models: 'tube' bend at fixed tube pulse height (x V^beta); 'digi' bend at the same digitiser mV in both paths; 'light' bend at the same light in all steps and both paths; shapes K (knee, 2 par) and S (smooth, 3 par). -> models.csv, scanpar.csv, scanres.csv"""
import warnings; warnings.filterwarnings('ignore'); from s2 import *; import sys
def fS(x,s,p,q): return x*(1+(x/s)**p)**(-q/p)
def finvS(m,s,p,q): g=np.geomspace(.01,20000,20001); return np.interp(m,fS(g,s,p,q),g)
def fit2(T,mode,shape,beta=True):
    st=T[['run','step','V']].drop_duplicates().reset_index(drop=True); si=T.merge(st.reset_index(),on=['run','step'])['index'].to_numpy(); st['F']=(st.run==224489).astype(float); r2=(T.run==224489).to_numpy().astype(float); ns=len(st); nj=len(K); j=T.j.to_numpy(); V=T.V.to_numpy(float)
    ref=int(np.argmax((st.step=='1200')&(st.run==224466))); b0=T[(T.run==224466)&(T.step=='1200')].set_index('j').m; b1=T[(T.run==224466)&(T.step=='1600')].set_index('j').m; h=np.median((b1/b0).dropna().iloc[:2]); L0=np.array([b0.get(i,b1.get(i,1.)/h) for i in range(nj)]); g0=np.array([np.median([mm/L0[jj] for jj,mm in zip(T.j[si==s],T.m[si==s])][:3]) for s in range(ns)])
    # gains: free per step within the split run; fan-out gain = split gain at the same V x R (both 'nom' steps free)
    def un(p): return np.insert(p[:ns-1],ref,0.),np.exp(p[ns-1:ns-1+nj]),p[ns-1+nj:]
    def mod(p):
        lg,L,q=un(p); x=np.exp(lg[si])*L[j]; R=np.exp(q[3]); u=x/np.where(r2>0,R,1.); u=u if mode!='light' else L[j]*100/L[0]
        y=x if mode=='digi' else u
        s=np.exp(q[0])*((V/1400)**q[1] if beta else 1.)
        c=(f(y,s,np.exp(q[2]))/y) if shape=='K' else (1+(y/s)**np.exp(q[2]))**(-1/(1+np.exp(-q[4]))/np.exp(q[2]))
        return x*c
    def res(p): q=p[ns-1+nj:]; return np.r_[(T.m-mod(p))/T.e,(q[1])/2,(q[2]-(-1 if shape=='K' else 1))/1.,(q[4]/2),(q[3]-.6)/.3]
    best=None
    for A in(80,160,300,600):
        p0=np.r_[np.delete(np.log(g0),ref),np.log(L0),np.log(A),.2,(-1.5 if shape=='K' else 1.),.6,0.]; q=least_squares(res,p0,x_scale='jac',loss='soft_l1',max_nfev=300)
        if best is None or q.cost<best.cost: best=q
    p=best.x; C=np.linalg.pinv(best.jac.T@best.jac); lg,L,q=un(p); return dict(chi2=2*best.cost,ndf=len(T)-len(p),q=q,cov=C[ns-1+nj:,ns-1+nj:],lg=lg,L=L,st=st,T=T.assign(fit=mod(p),x=np.exp(lg[si])*L[j]))
if __name__=='__main__':
    O=[];P=[];RR=[]
    for b in BARS:
        T=pd.concat([tab(224466,b),tab(224489,b)],ignore_index=True); r={}
        for mode,sh,be in(('tube','K',True),('tube','S',True),('tube','S',False),('digi','S',True),('light','S',True)):
            d=fit2(T,mode,sh,be); r[f'{mode}_{sh}'+('' if be else '_noV')]=d['chi2']
            if (mode,sh,be)==('tube','S',True): D=d
        q=D['q']; e=np.sqrt(np.diag(D['cov'])); P.append(dict(bar=b,s=np.exp(q[0]),beta=q[1],p=np.exp(q[2]),R=np.exp(q[3]),q=1/(1+np.exp(-q[4])),e_ls=e[0],e_beta=e[1],e_lR=e[3])); RR.append(D['T'].assign(bar=b)); O.append(dict(bar=b,ndf=D['ndf'],**r)); print({k:(v if isinstance(v,str) else round(v,1)) for k,v in O[-1].items()},{k:(v if isinstance(v,str) else round(v,3)) for k,v in P[-1].items()},flush=True)
    pd.DataFrame(O).to_csv('models.csv',index=False); pd.DataFrame(P).to_csv('scanpar.csv',index=False); pd.concat(RR).to_csv('scanres.csv',index=False)
