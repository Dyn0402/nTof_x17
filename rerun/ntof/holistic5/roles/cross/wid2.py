"""wid2.py -- early widths against the photon spectrum assumed, and the chi2 of the plastic energies for each. -> wid2.csv"""
from okw import *; import wts; from wts import *; import json
S=pd.read_parquet('cache/sim.parquet'); J=S.copy(); J['h']=1.; O=[]; T=S['T'].to_numpy(); _s=wts.spec; k3=dict(flat=1+0*T,soft=np.clip((7.7-T)/2.1,0,None),hard=(T>5)*1.,below55=(T<5.5)*1.); 
for s in (0.,.015,.025):
    M=mc(J,s); ok=sel(M)
    for n,f in k3.items():
        wts.spec=lambda t,f12,f=f:_s(t,f12)*f; W=weights(S,fr=(.62,.265,.35))
        for lab,k in (('8-26','8-26'),('26-76','26-76')):
            if lab=='26-76' and n!='flat': continue
            z=M[ok]; O.append(dict(s=s,photon=n,win=lab,**st(z,W[k][M.k][ok])))
O=pd.DataFrame(O); d=pd.read_csv('../pairs3/ok.csv').iloc[:2]; O['chi2']=[sum((r[x]-d.iloc[0 if r.win=='8-26' else 1][x])**2/(d.iloc[0 if r.win=='8-26' else 1][x+'_e']**2+dict(ox=.36,oy=.4,kx=2,ky=2.5)[x]**2) for x in ('ox','oy','kx','ky')) for _,r in O.iterrows()]; O.to_csv('wid2.csv',index=False); print(O.round(1).to_string())
