"""cascred.py -- tracked own-arm triggers of A and C per 1e5 27Al captures for the capsule variants (captrk's simcap.load, same edges) and the product captures x tracks -> cascred.csv"""
import os,sys; H=os.getcwd(); os.chdir('../captrk'); sys.path.insert(0,'.'); import simcap as S, pandas as pd, numpy as np; os.chdir(H); N=pd.read_csv('nv.csv').set_index('tag'); O=[]
for t in('base','alnose','tip'):
    n,T,e=S.load(H+f'/sim/{t}_[12]_arms.parquet')
    for a,i in(('A',2),('C',3)):
        f=e[e.arm==i].sort_values('own_p',ascending=False).drop_duplicates(['job','seed','event']); k=len(f)/S.NS; O.append(dict(var=t,arm=a,captures=n,per1e5=1e5*k/n,err=1e5*(k*1.)**.5/n,cap_per_1e4n=N.tot[t],product=k/n*N.tot[t]))
O=pd.DataFrame(O); b=O[O['var']=='base'].set_index('arm'); O['tracks_rel']=[r.per1e5/b.per1e5[r.arm] for r in O.itertuples()]; O['prod_rel']=[r.product/b['product'][r.arm] for r in O.itertuples()]; O['e_rel']=[np.hypot(r.err/r.per1e5,b.err[r.arm]/b.per1e5[r.arm]) for r in O.itertuples()]; O.to_csv('cascred.csv',index=False); print(O.round(3).to_string())
