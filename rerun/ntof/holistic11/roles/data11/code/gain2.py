"""gain2.py -- as gain.py with a limited range (.88-1.32), both 3He runs, smooth in time (local quadratic in the bin number, errors as weights) -> gains.npz g[target][class, bar, bin], e, and the unsmoothed points"""
from common import *; GG=np.arange(.88,1.3201,.005); CC=(.35,.5,.8,1.3,2.5,1e3); i0=64; OUT={}
WN=(1.2,2.9)
def scan(y,ref,MV,b,r0,nref=None):
    """y, ref: counts per mV bin. -> g, error, chi2/ndf"""
    lo,hi=[int(np.searchsorted(MV,float(sc.plastic_mV(x,b,run=r0)))) for x in WN]; LM=np.log(MV); LC=.5*(LM[1:]+LM[:-1]); cu=np.cumsum(np.r_[0,ref]); Ec=sc.plastic_MeV(np.exp(LC),b,run=r0)[0][lo:hi]; dE=np.diff(sc.plastic_MeV(MV,b,run=r0)[0])[lo:hi]; y=y[lo:hi]; nd=hi-lo-4
    if y.sum()<400: return np.nan,9.,np.nan
    x=[]
    for g in GG:
        s=np.diff(np.interp(LM-np.log(g),LM,cu))[lo:hi]; v=np.maximum(y,3)+s*(y.sum()/s.sum())**2; c_=[]
        for cc in CC: W=np.c_[s/s.sum()*y.sum(),np.exp(-(Ec-2)/cc)*dE*y.sum()/2]/v[:,None]**.5; p,*_=np.linalg.lstsq(W,y/v**.5,rcond=None); c_.append((((y/v**.5-W@p)**2).sum() if p[0]>.3 else 1e9))
        x.append(min(c_))
    x=np.array(x); j=int(x.argmin()); s2=max(1,x[j]/nd); w=np.abs(GG-GG[j])<.031; pf=np.polyfit(GG[w]-GG[j],x[w],2); g=GG[j]-pf[1]/2/pf[0] if pf[0]>0 and w.sum()>6 else GG[j]; ok=x<x[j]+s2; return float(np.clip(g,GG[j]-.02,GG[j]+.02)),max((GG[ok].max()-GG[ok].min())/2,(s2/pf[0])**.5 if pf[0]>0 else .05,.003),x[j]/nd
def smooth(g,e):
    o=np.ones(len(g)); se=np.ones(len(g))*.05; x=np.arange(len(g)); med=np.array([np.nanmedian(g[max(0,i-3):i+4]) for i in x]); e=np.where(np.isfinite(g)&(np.abs(g-med)<.06),e,9.)
    for i in x: w=np.exp(-.5*((x-i)/2.)**2)/e**2; A=np.vander(x-i,3); C=np.linalg.pinv((A*w[:,None]).T@A); gg=np.where(np.isfinite(g),g,1); o[i]=(C@((A*w[:,None]).T@gg))[2]; V=C@((A*(w**2*e**2)[:,None]).T@A)@C; se[i]=V[2,2]**.5
    return o,se
if __name__=='__main__':
    for tg in RUNS:
        H=0
        for r in RUNS[tg]:
            try: z=np.load(f'e_{r}.npz'); H=H+z['H']; MV=z['MV']
            except Exception: pass
        G=np.full((2,8,26),np.nan); E=G*0+9; X=G.copy()
        for c in(0,1):
            for i,b in enumerate(BAR):
                ref=H[c,i,i0+8*19:i0+8*23].sum(0)
                for k in range(26): G[c,i,k],E[c,i,k],X[c,i,k]=scan(H[c,i,i0+8*k:i0+8*k+8].sum(0),ref,MV,b,RUNS[tg][0])
        S=np.ones((2,8,27)); SE=S*.01
        for c in(0,1):
            for i in range(8): s,se=smooth(G[c,i,:20],E[c,i,:20]); S[c,i,:20]=s; SE[c,i,:20]=se
            print(tg,c); print(pd.DataFrame(S[c,:,:20].T.round(3),columns=BAR,index=TB[:20].round(0)).assign(mean=S[c,:,:20].mean(0).round(3),err=SE[c,:,:20].mean(0).round(3),scatter=np.nanmedian(np.abs(G[c,:,:20]-S[c,:,:20]),0).round(3),chi=np.nanmedian(X[c,:,:20],0).round(2)).to_string())
        OUT.update({f'g_{tg}':S,f'e_{tg}':SE,f'raw_{tg}':G,f'eraw_{tg}':E,f'chi_{tg}':X})
    np.savez('gains.npz',**OUT)
