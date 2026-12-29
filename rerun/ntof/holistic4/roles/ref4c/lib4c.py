"""lib4c.py -- own data reader and tube law (from the tables, not from resp.py). Gains can be moved per bar."""
import sys,os,numpy as np,pandas as pd
H4='/media/ucla/work/ntof_pass2/holistic4/'; H3='/media/ucla/work/ntof_pass2/holistic3/'; BARS=[a+b for a in 'ABCD' for b in '12']
TT=[l[1:].split(',') for l in open(H4+'response/scint_cal.patch') if l.startswith(('+period,','+none,','+pre,','+eqfan,','+prod,'))]
TB=pd.DataFrame(TT[1:],columns=TT[0]).set_index(['period','bar']).astype(float); LE=1.012
PER=dict(x='eqfan',none='none',B4C='pre',**{'3He':'pre','prod':'prod'}); RUN=dict(none=[224345,224347,224353],B4C=[224450,224452],**{'3He':[224457],'prod':[224570]}); F=dict(none=.154,B4C=.314,**{'3He':.9,'prod':1.})
def law(L,b,per,g=1.,ds=1.): r=TB.loc[(PER[per],b)]; u=r.k*g*np.asarray(L,float)/r.R; return r.R*u*(1+(u/(r.s*ds))**r.p)**(-r.q/r.p)
_c={}
def Z(r):
    if r not in _c: z=np.load(H3+f'ref3/room2/r_{r}.npz'); _c[r]={k:z[k] for k in z.files}
    return _c[r]
def cnt(per,b,E,t0,t1,g=1.,ds=1.):
    """counts per energy bin (E in light MeV as the simulation's smeared E), Q; time edges interpolated in ln t"""
    N=0.;Q=0.
    for r in RUN[per]:
        z=Z(r); C=np.vstack([np.zeros(400),np.cumsum(z['H_'+b],0)]); lt=np.log(z['TE']); f=lambda t:np.array([np.interp(np.log(t),lt,C[:,k]) for k in range(400)]); h=f(t1)-f(t0); N=N+np.diff(np.interp(law(E,b,per,g,ds),z['AE'],np.r_[0,np.cumsum(h)])); Q+=float(z['Q_'+b[0]])
    return N,Q
