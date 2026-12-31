"""a3.py -- largest number of early hard pulses (3-7 MeV) from aluminium that the two 28Al numbers allow; 3He; and the two-place answer"""
import pandas as pd,numpy as np
from scipy.optimize import minimize
g=pd.read_csv('al28_vol.csv').set_index('name'); C=pd.read_csv('../../holistic5/chain/cap1_vol.csv'); C=C[(C.Z==13)&(C.target=='3He')].groupby('name')[['hard','nw']].sum()
def grp(n):
    for k,p in(('plates+flange+wall plates','SupportPlate|WindowFlange_Al|Mech_plate_in'),('coil','h3_coil'),('capsule','He3Cap'),('gas frames','GasFrame'),('hold','hold_u'),('posts+other mech','Mech_'),('LS vessels','BackScint')):
        if any(q in n for q in p.split('|')): return k
    return 'hall, floor, columns'
T=g.groupby(grp)[['w5','b1','dec']].sum(); H=C.groupby(grp)[['hard','nw']].sum(); T=T.join(H).fillna(0); T['w/b']=T.w5/T.b1; T['hard/b1']=T.hard/T.b1; print(T.round(2)); print('hard total',T.hard.sum())
w,b,h=T.w5.values,T.b1.values,T.hard.values; W,eW,Bb,eB,ep=600.,50.,350.,25.,.15; n=len(w)
def lim(lab,use_w=True,d=2.71,mx=20.,s=1.):
    best=0
    for k in range(12):
        x0=np.r_[np.random.default_rng(k).uniform(0,2,n),1.]
        c=dict(type='ineq',fun=lambda x:d-(((x[n]*(x[:n]@w)-W)/eW)**2 if use_w else 0)-((x[n]*(x[:n]@b)-Bb)/eB)**2-((x[n]-1)/ep)**2); r=minimize(lambda x:-(x[:n]@h)/100,x0,bounds=[(0,mx)]*n+[(.5,1.6)],constraints=[c],method='SLSQP',options=dict(maxiter=400))
        if r.success and -r.fun*100>best and c['fun'](r.x)>-1e-3: best=-r.fun*100; X=r.x
    print(f'{lab:60s} hard <= {best:.0f} = {best/h.sum():.2f} x Geant4 | factors',dict(zip(T.index,X[:n].round(2))),'eff',X[n].round(2)); return best
lim('best fit cases, dchi2 .01',d=.01); lim('one-sided 95 %, factors 0-20'); lim('one-sided 95 %, factors 0-3',mx=3.); lim('one-sided 95 %, factors .3-3 ...',mx=2.)
lim('bars only, 95 %',use_w=False,mx=3.)
f=np.array([1.82 if k in('plates+flange+wall plates','coil') else .47 for k in T.index]); print('two-place best: hard %.0f of %.0f = %.2f ; uniform factor: walls 1.00 -> %.0f, bars .70 -> %.0f'%(f@h,h.sum(),f@h/h.sum(),h.sum(),.7*h.sum()))
near=np.array(['hall' not in k for k in T.index]); 
for q in(1.,1.38,1.5): print('near x',q,'hard',(h[near]*q).sum()+h[~near].sum())
