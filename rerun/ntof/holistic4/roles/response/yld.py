"""yld.py -- 12B decays asked for by the data against the energy cut, and data / Geant4 per band and bar, with the tube law (spec/closure.py, no sheet). Outside the fit: k from gamma lines only ('gamma'), width from tracks. 'final' = k of gains.csv; 'spec' and 'old' for comparison. -> yield_cut.csv, bands_tube.csv"""
import os,sys; H=os.getcwd()+'/'; import resp as RP,pandas as pd,numpy as np; os.chdir('../spec'); sys.argv=['x']; import closure as C; from closure import *; os.chdir(H); _r=pd.read_csv
class Tube:
    def __init__(s,kg=False,g=1.,w=1.): s.kg=kg; s.g=g; s.w=w
    def f(s,L,b): return RP.mV(np.asarray(L)*1.,b,'prod',dk=s.g*(RP.G.k_gamma[b]/RP.G.k_prod[b] if s.kg else 1.))
    def ab(s,b): a,c=RP.ab(b); return a*s.w,c*s.w
class SpecK(Tube):
    def f(s,L,b): r=_r('../spec/resp_2_K.csv').set_index('bar').loc[b]; return C.F.f(L,(r.k,r.c,r.L0),'K')
    def ab(s,b): r=_r('../spec/resp_2_K.csv').set_index('bar').loc[b]; return r.a,r.b
V=[('old',Old(),None),('spec',SpecK(),None),('gamma',Tube(True),None),('final',Tube(),None),('final +1.5 %',Tube(g=1.015),None),('final -1.5 %',Tube(g=.985),None),('width x1.15',Tube(w=1.15),None),('width x0.85',Tube(w=.85),None),('final, even runs',Tube(),0),('final, odd runs',Tube(),1)]; R=[];B=[]
for nm,r,h in V:
    N,e,Na,bd,o2,fs=run(r,h,.18); R.append(dict(v=nm,hw=N['hw'],**{f'r{c}':N[c]/N['hw'] for c in CUT[1:]},**{f'e{c}':e[c]/N['hw'] for c in CUT[1:]},rms5=np.std([Na[a][5.] for a in ARM],ddof=1)/N[5.],rms6=np.std([Na[a][6.] for a in ARM],ddof=1)/N[6.]))
    for b,(x,ex,m) in bd.items():
        y=o2[b]; n0=(y[0]-fs*y[3])[:3].sum()/y[2][:3].sum(); B+=[dict(v=nm,bar=b,lo=EB[i],r=x[i]/n0,er=ex[i]/n0,n0=n0) for i in range(len(x))]
R=pd.DataFrame(R); R.to_csv('yield_cut.csv',index=False); print(R.round(3).to_string(index=False)); B=pd.DataFrame(B); B.to_csv('bands_tube.csv',index=False)
for v in('old','spec','gamma','final'): x=B[B.v==v].pivot(index='bar',columns='lo',values='r'); print(v); print(x.round(2).to_string()); print('chi2 of 8 bars per band',{lo:round(((g.r-np.average(g.r,weights=1/(g.er**2+.0009)))**2/(g.er**2+.0009)).sum(),1) for lo,g in B[B.v==v].groupby('lo')})
