import numpy as np,pandas as pd
J=pd.read_parquet('cache/thru2.parquet'); M=pd.read_parquet('cache/thru.parquet',columns=['tag','ev','dax','day','mx','my']); J=J.merge(M,on=['tag','ev'])
J['k']=np.hypot(J.dax,J.day); pp=(J.paA>1000)&(J.paC>1000)
def m(z): q=z.t; md=q.median(); q=q[(q-md).abs()<9]; return f'{q.mean():+.2f} +- {q.std()/max(len(q),1)**.5:.2f} (n {len(z)})'
print('slope of cosmics-like: straight (kink<0.05) and both plastics'); 
for lo,hi in ((0,.03),(.03,.06),(.06,.1),(.1,.3)):
    z=J[pp&(J.k>=lo)&(J.k<hi)&(J.sl.abs()>.12)]; print(f' kink {lo}-{hi}: higher at A {m(z[z.sl>0])}   higher at C {m(z[z.sl<0])}')
z=J[(J.k<.05)&(J.sl.abs()>.12)&(J.paA>4000)&(J.paC>6000)]; print('both plastics MIP-like, straight: higher at A',m(z[z.sl>0]),' higher at C',m(z[z.sl<0]))
