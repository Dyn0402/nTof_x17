"""Does the time difference of the two wall ends move the wall edge (analogue sum of displaced pulses)? T_eq in slices of |t2-t1|, t>12 ms. -> dend.csv"""
import warnings; warnings.filterwarnings('ignore')
from teq import *
C=load(); L=C[C.t>12]; R=[]
for a in range(4):
    for g in(1,2,3,4):
        d,_=sel(L,a,'wall',g); 
        for lo,hi in((0,4),(4,8),(8,13),(13,30)): q=d[(d.dend.abs()>=lo)&(d.dend.abs()<hi)]; R.append(dict(ch='ABCD'[a]+str(g),d=f'{lo}-{hi}',med=d.dend.median(),**teq(q,X0[('wall',a)],40)))
R=pd.DataFrame(R); R.to_csv('dend.csv',index=False); print(R.pivot(index=['ch','med'],columns='d',values=['T_eq','T_err','near']).round(1).to_string())
print(C[C.t>12].groupby('arm').dend.apply(lambda s:s.isna().mean()))
