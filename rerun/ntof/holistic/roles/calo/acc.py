from q2a import *
import os
N={}
for F in sorted(glob.glob('trg3/*_224???.parquet')):
    if int(F[-14:-8])<224582: continue
    d=cal(pd.read_parquet(F)); d=d[d.hw&(d.P>=3.3)&(d.Wm>=.32)]; b=pd.read_parquet(F.replace('.parquet','_b.parquet')); d['ded']=d.bunch.map(dict(zip(b.bunch,b.q)))>6e12
    for k,v in d.groupby(['ctl','ded',pd.cut(d.t,[1,1.5,2,3,5,8,12,20,40,79])],observed=True).size().items(): N[k]=N.get(k,0)+v
S=pd.Series(N).unstack(0); S['acc%']=100*S[1]/S[0]; print(S.round(2).to_string())
