"""fold.py -- own straight-line fold of S2_outside with the carbon of each counter; error from bootstrap over source neutrons (idx), effective number, largest single share. -> fold.csv"""
import numpy as np,pandas as pd
W='/media/ucla/work/ntof_pass2/'; F=W+'holistic2/geant/field/'; X={n:pd.read_csv(F+f) for n,f in(('talys','sigma_np.csv'),('tendl','sigma_np_tendl.csv'))}
sg=lambda E,n:np.interp(E,X[n].E_MeV,X[n].sigma_mb,left=0)*(E>13.6)*1e-27
V=pd.read_csv(F+'b12_out_geant2.csv'); V['c']=V.volume.str.split(':').str[0]; M=pd.read_csv(F+'production.csv').set_index('cls')
def run(a,lab,nb=400):
    a=a[(a['pdg']==2112)&(a['E']>13.6)&(a['uz']>.02)]; ids,iv=np.unique(a['idx'],return_inverse=True); rg=np.random.default_rng(5); O=[]; E=a['E'].astype(float)
    for c in('plastic','liquid','lsvessel','wall','chamber'):
        v=V[V.c==c]; r=np.hypot(v.x_mm,v.z_mm)/10; ed=np.percentile(r,np.linspace(1,99,5)); z=np.zeros(len(a)); ys=np.percentile(v.y_mm/10,np.arange(5,100,10))
        # weight of each radial shell by the share of points (volume) in it, shells narrow so that the fall with radius is followed
        for r0,r1 in zip(ed[:-1],ed[1:]):
            for y in ys: d=(1965+y-1847)/a['uz']; rr=np.hypot(a['x']+a['ux']*d,a['y']+a['uy']*d); z+=.25*.1*a['w']*((rr>r0)&(rr<r1))/a['uz']/(np.pi*(r1**2-r0**2))
        k=M.carbon_g[c]/12*6.022e23
        for s in X:
            q=z*sg(E,s)*k; u=np.bincount(iv,weights=q); N=len(u); b=[u[rg.integers(0,N,N)].sum() for _ in range(nb)]; O.append(dict(src=lab,cls=c,xs=s,atoms=q.sum(),boot=np.std(b),p16=np.percentile(b,16),p84=np.percentile(b,84),neff=u.sum()**2/(u**2).sum(),maxshare=u.max()/u.sum(),nsrc=(u>0).sum(),flu=z.sum(),peak_share=q[(E>17)&(E<28)].sum()/q.sum(),low_inj=0))
    return pd.DataFrame(O)
if __name__=='__main__':
    o=run(np.load(W+'holistic3/beamsim/source/S2_outside.npy'),'beamsim'); o.to_csv('fold.csv',index=False); print(o.drop(columns='low_inj').round(3).to_string())
