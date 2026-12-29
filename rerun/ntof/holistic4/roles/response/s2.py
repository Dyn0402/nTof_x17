"""s2.py -- joint fit of the voltage scans: pulse height at fixed rate per 7e12 p, 2-11 ms. m = R_path * f(G_step * L_rank), f linear to m0(V)=A(V/1400)^beta, then compressed with kappa. Units: mV of the split path. -> scanfit.csv, scanres.csv"""
from scanlib import *; import sys; from scipy.optimize import least_squares; np.set_printoptions(linewidth=200,precision=3,suppress=True)
TB=slice(2,5); K=np.array([1200,700,450,300,200,130,85,55,35,22,14,9.]); LO=18.   # ranks per 7e12 p; pulses below LO mV are not used
def tab(r,b,tb=TB):
    O,TE,AE=load(r); R=[]
    for k,v in O.items():
        q=v['Q'][b[0]]; h=v['H'][b][tb].sum(0); V=v['V'] or VN[r][b]; m=mv_at(h,AE,K*q); s=(mv_at(h,AE,K*q*.9)-mv_at(h,AE,K*q*1.1))/.2; e=np.hypot(s/np.sqrt(K*q),.006*m)
        R+=[(r,k,V,j,m[j],e[j]) for j in range(len(K)) if m[j]>LO]
    return pd.DataFrame(R,columns=['run','step','V','j','m','e'])
def f(x,m0,kap): return np.where(x<m0,x,m0+(x-m0)/(1+kap*(np.maximum(x-m0,0))/m0))
def fit(T,free_norm=True):
    st=T[['run','step','V']].drop_duplicates().reset_index(drop=True); si=T.merge(st.reset_index(),on=['run','step']).set_index(T.index)['index'].to_numpy(); r2=(T.run==224489).to_numpy(); ns=len(st); nj=len(K); j=T.j.to_numpy(); V=T.V.to_numpy(float)
    # start: common scale from log means
    base=T[(T.run==T.run.iloc[0])&(T.step=='1200')].set_index('j').m; L0=np.array([base.get(i,np.nan) for i in range(nj)]); g=np.array([np.nanmedian([mm/L0[jj] for jj,mm in zip(T.j[si==s],T.m[si==s])]) for s in range(ns)]); top=T[(T.step=='1600')&(T.run==T.run.iloc[0])].set_index('j').m; bad=np.isnan(L0); L0[bad]=[top.get(i,1.)/g[st.step.eq('1600').to_numpy().argmax()] for i in np.where(bad)[0]]
    ref=int(np.argmax((st.step=='1200')&(st.run==T.run.iloc[0]))); two=r2.any()
    def un(p): lg=np.insert(p[:ns-1],ref,0.); L=np.exp(p[ns-1:ns-1+nj]); A,be,ka=np.exp(p[ns-1+nj]),p[ns+nj],np.exp(p[ns+1+nj]); lr=p[ns+2+nj] if two else 0.; return lg,L,A,be,ka,lr
    def res(p,out=False):
        lg,L,A,be,ka,lr=un(p); x=np.exp(lg[si])*L[j]; m=f(x,A*(V/1400)**be,ka)*np.exp(lr*r2)
        return m if out else np.r_[(T.m-m)/T.e,(be-1.5)/3,(np.log(ka)+1)/1.5]
    best=None
    for A in(100,200,350):
        p0=np.r_[np.delete(np.log(g),ref),np.log(L0),np.log(A),1.5,-1.]+0; p0=np.r_[p0,.3] if two else p0
        q=least_squares(res,p0,method='trf',max_nfev=300,x_scale='jac',loss='soft_l1'); best=q if best is None or q.cost<best.cost else best
    p=best.x; C=np.linalg.pinv(best.jac.T@best.jac); return un(p),np.sqrt(np.diag(C))[-(4 if two else 3):],T.assign(fit=res(p,True)),st.assign(lg=un(p)[0]),2*best.cost,len(T)-len(p)
if __name__=='__main__':
    runs=[int(x) for x in sys.argv[1:]] or [224466,224489]; O=[];RR=[]
    for b in BARS:
        T=pd.concat([tab(r,b) for r in runs],ignore_index=True); (lg,L,A,be,ka,lr),e,T,st,c2,nd=fit(T); 
        # power law of the gain from the fitted linear scales
        n=[np.polyfit(np.log(st.V[st.run==r].astype(float)),st.lg[st.run==r],1)[0] for r in runs]; O.append(dict(bar=b,m0_1400=A,e_m0=A*e[0],beta=be,e_beta=e[1],kappa=ka,R=np.exp(lr),chi2=c2,ndf=nd,**{f'n{r}':x for r,x in zip(runs,n)})); RR.append(T.assign(bar=b)); print(O[-1],flush=True)
    t='_'.join(map(str,runs)); pd.DataFrame(O).to_csv(f'scanfit_{t}.csv',index=False); pd.concat(RR).to_csv(f'scanres_{t}.csv',index=False); print(pd.DataFrame(O).round(3).to_string())
