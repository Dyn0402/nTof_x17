"""final.py -- unblinding."""
from life import *; import json
con=consts(); cl=lowc(con[0][1]); o=fit(con=con,cl=cl,hide=False); print('NEW mean life %.2f+-%.2f, T1/2 %.2f+-%.2f'%(o['tau'],o['err'],o['tau']*ln2,o['err']*ln2)); r=dict(tau=o['tau'],err=o['err'])
C=json.load(open('checks.json')); r['checks']={k:round((o['tau']+v[0])*ln2,3) for k,v in C.items()}; print({k:round(v,2) for k,v in r['checks'].items()})
for l,k in (('adopted',dict()),('adopted fit, A8 new',dict(a8=con[0][1],ea=con[1][1,1]**.5)),): q=fit(old=True,**k); print(l,'%.2f'%(q['tau']*ln2)); r[l]=q['tau']*ln2
q=fit(old=True,a8=con[0][1],kl=5.31-3.52-.309*11.3*0+0,ea=con[1][1,1]**.5); print('adopted, A8 new, pairs level as new (approx) %.2f'%(q['tau']*ln2))
q=fit(con=con,cl=(np.array([4.0,0,0]),cl[1]),hide=False); print('pairs constant 4.0 Hz flat: %.2f'%(q['tau']*ln2)); json.dump(r,open('final.json','w'))
