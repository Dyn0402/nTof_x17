"""total.py -- data / Geant4 for the three targets with own factors (fan_3he.csv, 3He geometry, all source energies), with gamma10's, and with both combined by their errors; own count of the raw ROOM1231 clusters -> total.csv"""
import numpy as np,pandas as pd; from fan import hard,PL
C='/media/ucla/work/ntof_pass2/holistic10/room10/cache/'; F=pd.read_csv('fan_3he.csv').set_index(['pl','Z']); g=pd.read_csv('../gamma10/factors.csv').set_index(['place','Z']); r=np.random.default_rng(8); FN={'none':'new_none_171','B4C':'new_B4C_224','3He':'new_3He_141','E_none':'new_E_none_42','E_3He':'new_E_3He_24'}; DATA=dict(none=273.68,B4C=399.86,**{'3He':1210.74}); H={}
for k,f in FN.items():
    x=np.load(C+f+'.npz'); t=x['t']/1e6; m=(t>1.008)&(t<20)&(x['kind']!=3); i=hard(x['p'][m,0],x['p'][m,1],x['arm'][m],'pre' if k in('B4C','3He','E_3He') else 'none',r,6); H[k]=pd.DataFrame(dict(Z=x['Z'][m][i],pl=PL(x['reg'][m][i]),fast=x['lo'][m][i]>1,w=x['w'][m][i]/6)).groupby(['pl','Z','fast']).w.sum().reset_index()
gz=pd.read_csv('../gamma10/elements.csv').query("target=='3He'").set_index('Z'); gz=gz['measured']/gz['G4 11.4 raw']; fz=(F.mine*F.G).groupby('Z').sum()/F.G.groupby('Z').sum()
def fac(kind,p,z,fast,rng=None):
    if z in(0,1,13): return 1.
    a=(F.mine.get((p,z),np.nan),F.err.get((p,z),np.nan)); b=(g.factor.get((p,z),np.nan),g.err.get((p,z),np.nan)); ok=lambda c:np.isfinite(c[0]) and np.isfinite(c[1]) and 0<c[1]<.35*c[0]
    if kind=='slow': s=(F.slow.get((p,z),np.nan),F.e_slow.get((p,z),np.nan)); a=s if ok(s) else a
    if kind=='split': s=(F.fast.get((p,z),np.nan),F.e_fast.get((p,z),np.nan)) if fast else (F.slow.get((p,z),np.nan),F.e_slow.get((p,z),np.nan)); a=s if ok(s) else a
    if kind=='g10': return b[0] if ok(b) else gz.get(z,1.)
    if kind=='both' and ok(a) and ok(b): w=np.array([a[1],b[1]])**-2.; return (a[0]*w[0]+b[0]*w[1])/w.sum()
    return a[0] if ok(a) else (b[0] if ok(b) and kind=='both' else fz.get(z,gz.get(z,1.)))
O=[]
for p,d in DATA.items():
    x=pd.concat([H[p],H['E_3He' if p=='3He' else 'E_none']]); q=dict(target=p,data=d,raw=x.w.sum())
    for k in('g10','mine','slow','split','both'): v=sum(w*fac(k,a,z,f) for a,z,f,w in x[['pl','Z','fast','w']].itertuples(index=False)); q[k]=v; q['r_'+k]=d/v
    O.append(q)
O=pd.DataFrame(O); O.to_csv('total.csv',index=False); print(O.round(3).to_string())
