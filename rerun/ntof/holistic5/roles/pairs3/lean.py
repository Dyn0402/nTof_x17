"""lean.py -- horizontal shift of single tracks in three bands of height (form 2 of the fit) -> lean of the source relative to the simulated capsule. -> lean.csv"""
import sys; sys.argv=['x']
from single3 import *
S,_=simlib.read([HERE+'/dig/'+t for t in ('d1','s1','s2')]); d=dat(); do=dat(True); O=[]
for a in 'ACD':
    s,D,C=simarm(S,a,8),datarm(d,a),datarm(do,a)
    for lo,hi in ((-90,-45),(-45,-15),(-15,30)):
        f=lambda Z:tuple(q[(Z[3]>=lo)&(Z[3]<hi)] for q in Z); r=run(f(D),f(s),a,None,f(C)); r=[x for x in r if x['view']=='horiz']; O+=[dict(r[0],lo=lo,ymid=np.median(f(s)[3]))] if r else []
O=pd.DataFrame(O); O['e']=O.e_mean*np.sqrt(np.maximum(O.chi2/O.ndf,1)); O.to_csv('lean.csv',index=False); print(O[['sample','lo','ymid','n','mean','e','chi2','ndf']].round(2).to_string())
for a,z in O.groupby('sample'): w=1/z.e**2; x=z.ymid-(w*z.ymid).sum()/w.sum(); b=(w*x*z['mean']).sum()/(w*x*x).sum(); print(a,'lean %.3f +- %.3f'%(b,(w*x*x).sum()**-.5))
