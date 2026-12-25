"""Range systematics of the plastic scale + spectra figure. Bar1 = sim L, bar2 = sim R. -> escale_sys.csv, fig_plastic_12B.png"""
import warnings; warnings.filterwarnings('ignore')
import os,re,numpy as np,pandas as pd
src=open('escale.py').read(); i=src.index("for ai,a in enumerate('ABCD'):"); exec(src[:i])
KP.update(B1=70.,B2=58.); D4=[]; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; fig,ax=plt.subplots(2,4,figsize=(15,7.5),sharex=True)
for ai,a in enumerate('ABCD'):
    d=D[D.arm==ai]; W=d[['s0','s1','s2','s3']].to_numpy(); ew=np.array([EW[a,g] for g in(1,2,3,4)]); d=d[(W>1.15*ew).any(1)]; s=S[S.A==ai]; G=s[['g0','g1','g2','g3']].to_numpy(); s=s[G.max(1)>.36]; q=O[O['a']==ai]; q=q[q['w']>1.15*ew.min()]
    for bar,e1,e2 in((1,'pL','pR'),(2,'pR','pL')):
        n=f'{a}{bar}'; p=d[f'p{bar}'].to_numpy(); m=p/KP[n]>d[f'p{3-bar}'].to_numpy()/KP[f'{a}{3-bar}']; e=s.loc[s[e1]>s[e2],e1].to_numpy(); k0=KP[n]
        for l in(1.08,1.2,1.4):
            for h in(4.5,6,8,11): 
                r=fitk(p[m],q['p'][q['bar']==bar],e,k0,3.4,l*EP[a,bar],h*k0,.15); D4.append(dict(bar=n,lo=l,hi=h,k=r[0]*k0,res=r[2],chi2=r[3]))
        z=pd.DataFrame(D4); z=z[z.bar==n]; k=z.k.median(); rs=z.res.median(); b=np.arange(1.6,14,.25); c=.5*(b[1:]+b[:-1]); h=np.histogram(p[m]/k,b)[0]; ho=np.histogram(q['p'][q['bar']==bar]/k,b)[0]*fo; es=np.concatenate([e+rng.normal(size=len(e))*rs*np.sqrt(np.maximum(e,0)*3.4) for _ in range(5)]); g=np.histogram(es,b)[0]/5.; f=(c>1.2*EP[a,bar]/k)&(c<7); N=(h-ho)[f].sum()/g[f].sum()
        x=ax[bar-1,ai]; x.errorbar(c,h-ho,np.sqrt(h+ho*fo),fmt='o',ms=3,color='#1f4e79',label='data 40-74 ms, cosmics subtracted'); x.step(c,g*N,where='mid',color='#d9822b',label='$^{12}$B simulation (shape norm.)'); x.plot(c,ho,color='0.6',lw=1,label='cosmics (beam-off)'); x.axvline(EP[a,bar]/k,color='0.4',ls=':'); x.set_yscale('log'); x.set_ylim(1,None); x.set_title(f'plastic {n}: {k:.1f} mV/MeV, norm {N:.2f}',fontsize=10.5)
        if bar==2: x.set_xlabel('energy in the bar [MeV]')
        if ai==0: x.set_ylabel('triggers / 0.25 MeV')
ax[0,0].legend(fontsize=8); fig.tight_layout(); fig.savefig('fig_plastic_12B.png',dpi=130)
Z=pd.DataFrame(D4); Z.to_csv('escale_sys.csv',index=False); print(Z.pivot(index='bar',columns=['lo','hi'],values='k').round(1).to_string()); print(Z.groupby('bar').k.describe().round(2).to_string()); print(Z.groupby('bar').res.median())
