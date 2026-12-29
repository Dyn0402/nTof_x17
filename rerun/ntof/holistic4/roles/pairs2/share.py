"""share.py -- share of own triggers with a full track per arm, 12B in the wrap, four-arm sample B2_1 (3e5 decays) -> share.csv"""
from simlib import *
d,N=read(['/media/ucla/work/ntof_pass2/holistic3/xs/nosheet/sim/B2_1']); O=[]
for i,a in enumerate(L): q=d[(d.arm==i)&d.tr]; O.append(dict(arm=a,share=q.trk.mean(),err=np.sqrt(q.trk.mean()*(1-q.trk.mean())/len(q)),n=len(q)))
O=pd.DataFrame(O); O.to_csv('share.csv',index=False); print(O)
