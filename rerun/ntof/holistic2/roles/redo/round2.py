"""round2.py -- every number of round 2 in one place: pair counts present / first gate repair / four cuts, vertex tables, correlated fraction. -> round2.csv"""
import pandas as pd,os
D={'present':'/media/ucla/work/ntof_pass2/ana','r4, 2 cuts':'/media/dylan/data/x17/holistic2/redo/ana_r4','r4, 4 cuts':'/media/dylan/data/x17/holistic2/redo/ana_r4g'}; O=[]
for k,d in D.items():
    for a in 'AC':
        for kind in ('same_chamber','same_chamber_late'):
            f=f'{d}/{kind}/pass1_{a}/pairs.parquet'
            if not os.path.exists(f): continue
            p=pd.read_parquet(f,columns=['mixed','vertex','tag_A','wall','wall2']); r=p[~p.mixed.astype(bool)]; m=p[p.mixed.astype(bool)]; row=dict(set=k,arm=a,kind=kind,pairs=len(r),coinc=int(r.tag_A.sum()),wall=int(r.wall.sum()),wall2=int(r.wall2.sum()),vertex=int(r.vertex.sum()),vertex_expected=m.vertex.mean()*len(r),vertex_coinc=int((r.vertex&r.tag_A).sum()))
            v=pd.read_csv(f'{d}/{kind}/pass1_{a}/vertex_excess.csv').iloc[0]; row.update(ratio=v.ratio,ratio_err=v.err); O.append(row)
O=pd.DataFrame(O); print(O.round(3).to_string()); O.to_csv(os.path.dirname(os.path.abspath(__file__))+'/round2.csv',index=False)
for k,d in D.items():
    f=d+'/same_chamber/cmp_pass1/cmp_tof_fit.csv'
    if os.path.exists(f): print(k); print(pd.read_csv(f)[['arm','events','pairs','a','a_err','b','chi2']].to_string())
