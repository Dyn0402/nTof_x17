"""acc.py -- acceptance per 1000 decays with (w) and without (n) the rear sheet; D disc, P plate+ring, S slow, C capsule (drawn, pose (6,0)) -> h/acc.csv"""
import sys; sys.path.insert(0,'.'); import importlib.util,pandas as pd,numpy as np
sp=importlib.util.spec_from_file_location('ac','accept.py'); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); F='/media/ucla/work/ntof_pass2/holistic3/fastdata/h/sim/'
R=[]
for s in 'CDPS':
    for k in 'wn':
        a=m.acc(F+f'{s}{k}_light.f32')
        for c in('hw',3.3,4,5,6,7,7.75): R.append(dict(src=s,sheet=k,cut=str(c),p=sum(a[x,c][0] for x in 'ABCD'),e=sum(a[x,c][1]**2 for x in 'ABCD')**.5,**{x:a[x,c][0] for x in 'ABCD'}))
R=pd.DataFrame(R); R.to_csv('h/acc.csv',index=False); P=R.pivot(index=['src','cut'],columns='sheet',values='p'); E=R.pivot(index=['src','cut'],columns='sheet',values='e'); P['factor']=P.n/P.w; P['err']=P.factor*np.hypot(E.n/P.n,E.w/P.w); print(P.round(3).to_string())
