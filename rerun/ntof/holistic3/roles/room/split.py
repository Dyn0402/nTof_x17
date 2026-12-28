"""split.py -- triggers data / Geant4 without the sheet split into: singles above the hardware edge x P(wall | above the edge); singles above the edge = singles 3-8 MeV x (spectrum shape between edge and 3 MeV). Six bars. Also the P of the counts that Geant4 lacks, P against time and track share in A, C at 4-7 ms. -> split.csv"""
import pandas as pd,numpy as np; six=['A1','A2','B2','C1','C2','D1']; R=[]
def g(tag): return pd.read_csv(f'base_data{tag}.csv'),pd.read_csv(f'base_mc{tag}.csv')
for sc in('','_0.95_1','_1.05_1'):
    D,M=g(sc)
    for t in('none','B4C','3He'):
        d=D[(D.per==t)&D.bar.isin(six)].sum(numeric_only=True); m=M[(M.set==t)&M.bar.isin(six)].sum(numeric_only=True); r=lambda a:d[a]/m[a]; e=lambda a:m['v_'+a]**.5/m[a]
        q=dict(sc=sc or '1.0',t=t,trig=r('trig'),e_trig=r('trig')*e('trig'),s3=r('s3'),e_s3=r('s3')*e('s3'),shape=r('se')/r('s3'),Pedge=r('trig')/r('se'),e_Pedge=r('trig')/r('se')*e('trig'),Pd=d.trig/d.se,Pm=m.trig/m.se,se_d=d.se,se_m=m.se,P_lack=(d.p3-m.p3)/(d.s3-m.s3),e_lack=m.v_p3**.5/(d.s3-m.s3)); R.append(q)
R=pd.DataFrame(R); R.to_csv('split.csv',index=False); pd.set_option('display.width',240); print(R.round(3).to_string(index=False))
for w in('_t1.0079-4','_t4-7','_t7-19.95'):
    D,M=g(w); print(w)
    for t in('none','B4C','3He'):
        d=D[(D.per==t)&D.bar.isin(six)].sum(numeric_only=True); m=M[(M.set==t)&M.bar.isin(six)].sum(numeric_only=True); a=M[(M.set==t)&M.bar.str[0].isin(['A','C'])].sum(numeric_only=True)
        print(f"  {t:5s} soft {d.soft/m.soft:.2f} hard {d.hard/m.hard:.2f} P data {d.p3/d.s3:.3f} G4 {m.p3/m.s3:.3f} ratio {(d.p3/d.s3)/(m.p3/m.s3):.2f}+-{(d.p3/d.s3)/(m.p3/m.s3)*m.v_p3**.5/m.p3:.2f} trig {d.trig/m.trig:.2f}  track share G4 A,C {a.trk/a.trig:.3f}+-{a.v_trk**.5/a.trig:.3f}")
