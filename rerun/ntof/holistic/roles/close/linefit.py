"""linefit.py -- X-ray lines in the blob spectrum: Ar 2.96, steel (Fe 6.40, Cr 5.41, Ni 7.47 in the ratio 1:0.25:0.11), Cu 8.05 + 13 % 8.90; each line above the Ar edge (3.2 keV) with a 10 % escape peak at E-2.96; flat part from 2 to 14 keV.
Free: energy scale k, resolution (s^2 = a^2 + b^2/E, b fixed to a single value), three line areas, flat. s < 100 mm. -> linefit.csv, fig_blob_spectrum.png"""
import sys; sys.path.insert(0,'.'); import numpy as np,pandas as pd; from scipy.optimize import minimize; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from spec import norm
B=pd.read_parquet('blobs.parquet'); B=B[B.s<100]; EM={'A':5.02,'C':5.32}; ed=np.arange(1.5,14.01,.25); c=(ed[1:]+ed[:-1])/2; w=.25
L=[[(2.96,1)],[(5.41,.18),(6.40,.74),(7.47,.08)],[(8.05,.88),(8.90,.12)]]
def g(E,k,a): m=E*k; s=m*np.hypot(a,.12/np.sqrt(E/5.9)*.9); return np.exp(-.5*((c-m)/s)**2)/s/2.5066*w
def shapes(k,a):
    o=[]
    for l in L: o.append(sum(f*((.9*g(E,k,a)+.1*g(E-2.96,k,a)) if E>3.2 else g(E,k,a)) for E,f in l))
    return np.array(o+[np.ones_like(c)*w/12.5])
def fit(h,free=(1,1,1,1)):
    def f(p): m=np.maximum((np.abs(p[2:])*np.array(free))@shapes(p[0],abs(p[1])),1e-6); return 2*(m-h+np.where(h>0,h*np.log(np.maximum(h,1e-9)/m),0)).sum()
    n=h.sum(); b=min((minimize(f,[k0,.12,n*.2,n*.3,n*.3,n*.2],method='Nelder-Mead',options=dict(maxiter=20000,maxfev=20000,xatol=1e-4,fatol=1e-4)) for k0 in (.95,1.05)),key=lambda r:r.fun); return b.x,b.fun
if __name__=='__main__':
    O=[]; fig,ax=plt.subplots(1,2,figsize=(10.5,4)); rng=np.random.default_rng(1)
    for x,a in zip(ax,'AC'):
        h=np.histogram(B[(B['sample']=='beam')&(B.arm==a)].E,ed)[0]; p,D=fit(h); m=np.abs(p[2:]); q=np.array([fit(rng.poisson(m@shapes(p[0],abs(p[1]))))[0] for _ in range(25)]); r=dict(arm=a,n=h.sum(),scale=p[0],scale_err=q[:,0].std(),res=abs(p[1]),deviance=D,ndf=len(h)-6)
        for i,nm in enumerate(('Ar','steel','Cu','flat')): r[nm]=m[i]; r[nm+'_err']=np.abs(q[:,2+i]).std()
        for nm,fr in (('no_Ar',(0,1,1,1)),('no_Cu',(1,1,0,1)),('no_steel',(1,0,1,1)),('no_lines',(0,0,0,1))): r['dD_'+nm]=fit(h,fr)[1]-D
        O.append(r); S=shapes(p[0],abs(p[1])); x.errorbar(c,h,np.sqrt(np.maximum(h,1)),fmt='o',ms=3.5,color='k',lw=.8,label=f'point-like second "tracks", {h.sum()}'); x.plot(c,m@S,color='#2a6fb0',lw=1.6,label='lines + flat part')
        for i,(nm,col) in enumerate((('Ar K, 2.96 keV','#c8553d'),('steel K, 5.4–7.5 keV','0.45'),('Cu K, 8.05 keV','#d99a2b'),('flat','0.75'))): x.plot(c,m[i]*S[i],color=col,lw=1.1,ls='--' if i<3 else ':',label=nm)
        hm=np.histogram(B[(B['sample']=='cosmic')&(B.arm==a)].E,ed)[0]; x.set(title=f'Chamber {a}',xlabel='energy [keV], from the single-track charge scale',ylabel='events per 0.25 keV',xlim=(1.5,14)); x.set_ylim(0); x.legend(frameon=False,fontsize=8); x.spines[['top','right']].set_visible(False)
    fig.tight_layout(); fig.savefig('fig_blob_spectrum.png',dpi=150); O=pd.DataFrame(O); O.to_csv('linefit.csv',index=False); print(O.round(3).T.to_string())
