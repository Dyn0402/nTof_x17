"""Bootstrap (singles and pairs, so the threshold error is included) of the overlap flag; variant fixed: slices of 2, four fifths / T2_0.7."""
import re,numpy as np
src=open('pair_ana.py').read(); src=src.replace("s2.median()/s1.median(); out.append(r)","s2.median()/s1.median(); G[(a,v)]=(s1.to_numpy(float),s2.to_numpy(float)); out.append(r)"); G={}; import sys; sys.argv=['x','A','C']; exec(src.split("O=pd.DataFrame")[0]); R=np.random.default_rng(0); o=[]
for a in 'AC':
    B={}
    for v in ('Q','T2_0.7','chi'):
        s1,s2=G[(a,v)]; idx=np.random.default_rng(3); b=[]
        for _ in range(500): x,y=idx.choice(s1,len(s1)),idx.choice(s2,len(s2)); b.append([(y>np.quantile(x,q)).mean() for q in (.9,.95,.99)])
        b=np.array(b); B[v]=b; o.append((a,v,*np.round(np.r_[[(s2>np.quantile(s1,q)).mean() for q in (.9,.95,.99)],b.std(0)],3)))
O=pd.DataFrame(o,columns=['arm','var','eff10','eff5','eff1','e10','e5','e1']); print(O.to_string()); O.to_csv('pair_boot.csv',index=False)
