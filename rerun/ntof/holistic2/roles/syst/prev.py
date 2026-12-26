"""prev.py -- does the yield per proton in the 12B window depend on the pulse before?  i8 = sum over earlier pulses of (their protons / own protons) exp(-dt/1.21 s). Dead time per run and class as stab.py, cosmics subtracted. Runs >= 84. -> prev.csv
Expectation (written first): parasitic pulses have the larger i8; with ref_life's slope of +4.7 % per unit of i8 this gives part of the -1.1 % dedicated/parasitic difference."""
import numpy as np,pandas as pd,io,contextlib
src=open('stab.py').read().split("def med(")[0]
exec(src)
B=B.sort_values('t0').reset_index(drop=True); t=B.t0.to_numpy(); I=B.I.to_numpy(float); s=np.zeros(len(B))
for k in range(1,12): d=t[k:]-t[:-k]; s[k:]+=np.where((d>.5)&(d<15),I[:-k]*np.exp(-d/1.21),0)
B['i8']=s/I; B['w']=[W['l'].w.get((r,c),np.nan) for r,c in zip(B.run,B.cls)]; B['rn']=B.run.str[4:].astype(int); b=B[(B.rn>=84)&B.w.notna()]; print(b.groupby('cls').i8.describe().round(3).to_string())
def rt(g): y=(g.n_l*g.w).sum()-COS['l']*len(g); P=g.I.sum()*1e10/7e12; return y/P,np.sqrt((g.n_l*g.w**2).sum())/P
O=[]
for par in ('all','even','odd'):
    c=b if par=='all' else b[b.rn%2==(par=='odd')]
    for cl,g in c.groupby('cls'):
        for lo,hi in ((-1,.02),(.02,.1),(.1,.3),(.3,.6),(.6,1.5),(1.5,9)):
            z=g[(g.i8>lo)&(g.i8<=hi)]
            if len(z)>500: O.append((par,cl,lo,hi,len(z),z.i8.mean(),*rt(z)))
O=pd.DataFrame(O,columns='runs cls lo hi pulses i8 rate err'.split()); O.to_csv('prev.csv',index=False); print(O.round(3).to_string())
for par,q in O.groupby('runs'):
    X=np.c_[np.ones(len(q)),q.i8,q.cls=='ded']/q.err.to_numpy()[:,None]; C=np.linalg.inv(X.T@X); p=C@X.T@(q.rate/q.err); r=(q.rate/q.err-X@p); print(par,'slope %.2f +- %.2f %% per unit of i8, dedicated-parasitic at equal i8 %.2f +- %.2f %%, chi2 %.1f/%d'%(100*p[1]/p[0],100*C[1,1]**.5/p[0],100*p[2]/p[0],100*C[2,2]**.5/p[0],(r**2).sum(),len(q)-3))
# run-to-run scatter after the correction for the earlier pulses
from scipy.optimize import minimize_scalar
def exc(y,e):
    s=np.linspace(0,.05,2001)*y.mean(); L=[-.5*((y-(y/(e**2+q*q)).sum()/(1/(e**2+q*q)).sum())**2/(e**2+q*q)+np.log(e**2+q*q)).sum()-.5*np.log((1/(e**2+q*q)).sum()) for q in s]; return 100*s[int(np.argmax(L))]/y.mean()
z=pd.DataFrame([(r,*rt(g),(g.i8*g.I).sum()/g.I.sum()) for r,g in b.groupby('rn')],columns='run y e i8'.split()); z=z[z.e/z.y<.05]; print('protons-weighted i8 per run %.3f-%.3f, campaign %.3f'%(z.i8.min(),z.i8.max(),(b.i8*b.I).sum()/b.I.sum())); print('excess scatter raw %.2f %%, corrected %.2f %%'%(exc(z.y.to_numpy(),z.e.to_numpy()),exc((z.y/(1+.0497*z.i8)).to_numpy(),z.e.to_numpy())))
