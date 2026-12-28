"""Br 35.8 eV and Al 5.9 keV excess per 7e12 p, 3He runs against the Marex target runs and no target (role flight's histograms, my fit)"""
from height import *
for lab,runs in (('3He 224570',['224570']),('3He 224672',['224672']),('Marex',['224355','224363','224367','224401']),('none',['224345','224347','224353'])):
    Y=0;pr=0
    for r in runs:
        z=np.load(f'../flight/d/f_{r}.npz'); TE=z['TE']/1e3; pr+=z['prot'].sum()/7e12
        for k in z.files:
            if k[:5]=='H_PSS': Y=Y+z[k].sum(0)[:,6:16].sum(1)
    out=[]
    for i in (0,2):
        v,T=reb(Y,TE,*WIN[i],4); B=design(T,4); s=tem(i,19.655,0,T); w=1/np.sqrt(np.maximum(v,1)); D=np.c_[B,s]*w[:,None]; C=np.linalg.pinv(D.T@D); c=C@D.T@(v*w); out+=[c[-1]*s.sum()/pr,C[-1,-1]**.5*s.sum()/pr]
    E,S=rd('13_27_Aluminum'); v,T=reb(Y,TE,14.5,23,8); B=design(T,3); d,p=spread(5900); best=(9e99,)
    for H in np.arange(19.6,19.85,.01):
        vv=(H+d)[:,None]/(T[None]+H/C_ if False else T[None]+H/299.792458); En=939.565e6*(1/np.sqrt(1-(vv/299.792458)**2)-1); s=(p[:,None]*np.where((En>5e3)&(En<7e3),np.interp(En,E,S),0)).sum(0); s/=s.max(); w=1/np.sqrt(np.maximum(v,1)); D=np.c_[B,s]*w[:,None]; Q=np.linalg.pinv(D.T@D); c=Q@D.T@(v*w); x=((v*w-D@c)**2).sum()
        if x<best[0]: best=(x,H,c[-1]*s.sum()/pr,Q[-1,-1]**.5*s.sum()/pr)
    print(f'{lab:11s} pulses {pr:.0f}  Br35.8 {out[0]:.3f}+-{out[1]:.3f}  Br101 {out[2]:.3f}+-{out[3]:.3f}  Al5.9k {best[2]:.3f}+-{best[3]:.3f} (H {best[1]:.2f}, chi2 {best[0]:.0f}/{len(v)-6})  Br35.8/Al {out[0]/best[2]:.2f}')
