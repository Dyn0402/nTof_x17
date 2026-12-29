"""limit.py -- illustration only: expected 90 % CLs limit on accepted pairs for a counting experiment in the X17 region with the background and its error of sens.csv -> prints, limit3.csv"""
import pandas as pd,numpy as np; s=pd.read_csv('sens3.csv').set_index('sample'); O=[]
for k in ('all pairs','AC all'):
    rng=np.random.default_rng(1); b,e,eps=s.background[k],s.e_background[k],s.x17_per_unit_BR[k]; B=np.clip(rng.normal(b,e,40000),0,None); g=np.arange(0,80,.5); T=np.array([rng.poisson(B+x) for x in g])
    ul=lambda n: np.interp(-.1,-(T<=n).mean(1)/(T[0]<=n).mean(),g); m=int(np.median(T[0])); O.append(dict(sample=k,background=b,err=e,median_count=m,expected_limit_pairs=ul(m),pairs_per_X17_per_capture=eps,expected_X17_per_capture=ul(m)/eps))
O=pd.DataFrame(O); O.to_csv('limit3.csv',index=False); print(O.round(3).to_string())
