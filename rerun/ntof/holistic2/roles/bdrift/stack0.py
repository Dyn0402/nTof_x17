import numpy as np,pandas as pd
S=pd.read_csv('sparks.csv'); S=S[S.run>=84]
T=pd.read_parquet('cache/ev.parquet'); T=T[T.coinc_B&(T.ms>=20)]
tt=T.t.to_numpy(); cs=np.r_[0,np.cumsum(T.has)]
print(len(T),T.has.mean())
for nm,s in (('dip>5',S[S.dip>5]),('dip 3-5',S[S.dip.between(3,5)]),('1.4<dip<3',S[S.dip.between(1.4,3)]),('0.9-1.4',S[S.dip.between(.9,1.4)]),('dip<.9',S[S.dip<.9])):
    e=np.array([-600,-300,-120,-60,-30,-15,-10,-5,-2,0,2,5,10,15,30,60,120,300,600]); r=[]
    for a,b in zip(e[:-1],e[1:]):
        i=np.searchsorted(tt,s.t+a); j=np.searchsorted(tt,s.t+b); r.append((cs[j]-cs[i]).sum()/max((j-i).sum(),1))
    print(nm,len(s)); print('  ',dict(zip([f'{a}' for a in e[:-1]],np.round(r,3))))
