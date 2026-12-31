"""toy: missing part in the page's method, own code; page reproduced, then corrected"""
import numpy as np,pandas as pd
o=np.load('/media/ucla/work/ntof_pass2/holistic8/soft/obs.npz'); L=[str(x) for x in o['LAB']]; j=[L.index('P3-5'),L.index('P5-7')]; R=pd.read_csv('/media/ucla/work/ntof_pass2/holistic10/refroom10/m4.csv',index_col=0); N=200000; g=np.random.default_rng(9); n=g.normal
E=lambda p:'E_3He' if p=='3He' else 'E_none'
def old(p): return np.array([[o['g_'+x][k][:,j].sum() for k in(0,1)]+[o['g_'+x][2:][:,:,j].sum()] for x in(p,E(p))]),sum(o['gv_'+x][:,:,j].sum() for x in(p,E(p)))**.5
def new(p,w='hard w(11.4.3)'): return np.array([[R[x]['H'],R[x]['Al'],R[x][w]-R[x]['H']-R[x]['Al']] for x in(p,E(p))]),(R[p]['var']+R[E(p)]['var'])**.5
def miss(p,G,sg,fl,al,efl=.02,lab='',alfl=None):
    d=o['d_'+p][:,j].sum(); s=n(0,.025,N)+n(0,.02,N); e=n(1,.15,N); f=n(1,efl,N); a=n(*al,N).clip(0)*n(1,.15,N) if al else n(1,.15,N); c=[fl*G[:,0].sum(),(alfl or fl)*(al[0] if al else 1)*G[:,1].sum(),fl*G[:,2].sum()]
    M=d*(1+1.1*s)-f*(fl*n(1,.08,N)*(G[0,0]+e*G[1,0])+fl*np.exp(n(0,.25,N))*(G[0,2]+e*G[1,2]))-(alfl or fl)*a*(G[0,1]+e*G[1,1])+n(0,sg,N); m=d-sum(c); print(f'{p:5s}{lab:46s} data {d:.0f} H {c[0]:.1f} Al {c[1]:.0f} other {c[2]:.0f} missing {m:.0f} +- {M.std():.0f} = {100*m/d:.0f} +- {100*M.std()/d:.0f} %'); return m
oa=dict(none=(.92,.15),B4C=(.75,.20),**{'3He':(.64,.09)}); Rn=dict(none=136.17/107.75,B4C=195.32/183.14,**{'3He':1.}); na={p:(oa[p][0]*Rn[p],oa[p][1]*Rn[p]) for p in oa}; na['3He']=(.70,.09); print('28Al factors new',na)
for p in oa:
    G,s=old(p); miss(p,G,s,.96,oa[p],lab='page (flux twice)'); miss(p,G,s,1.,oa[p],lab='page, flux once'); G,s=new(p,'hard w(11.2.1)'); miss(p,G,s,1.,na[p],lab='new G4, wrong photon weights'); G,s=new(p); miss(p,G,s,1.,na[p],efl=.07,lab='NEW, right weights, flux 7 %'); miss(p,G,s,1.,None,efl=.07,lab='NEW, aluminium not scaled'); miss(p,G,s,1.,(1.4,.01),efl=.07,lab='aluminium at limit 1.4'); miss(p,G,s,1.,(1.5,.01),efl=.07,lab='aluminium at 1.5')
