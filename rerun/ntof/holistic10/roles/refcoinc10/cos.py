"""cos.py -- beam-off: tags and partners per second"""
from lib10 import *; import glob,json; R=[224678,224679,224680,224681,224682,224683,224684,224685,224686]; import os; R=[r for r in R if os.path.exists(f'run/p_{r}.npz')]; D=[load(r) for r in R]
for q,(d,r) in enumerate(zip(D,R)): d['K']=d['K']+1e14*q; 
d={k:np.concatenate([x[k] for x in D]) for k in('K','C','E','T')}; nb=sum(int(x['nL']) for x in D); b=d['K']%1e9; print('bunches',nb,'tof range ms',b.min()/1e6,b.max()/1e6); h=np.histogram(b/1e6,np.arange(0,84,4))[0]; print(h); live=nb*.0749; print('live s',live)
bb=d["K"]%1e9; kk=(bb>5e6); d={k:v[kk] for k,v in d.items()}
o,n=offs(d); np.save('run/off_cos.npy',o); print('offsets plastics',np.round(o[:,:8],0).tolist())
for lo,hi in((1,1.5),(1.5,3),(3,7),(7,12),(12,40)):
    T,i,j,dt=pairs(d,lo,hi); C=d['C'].astype(int); x=dt-np.nan_to_num(o[C[T[i]],C[j]]); k=kind(C[T[i]],C[j]); on=np.abs(x)<W; of=(np.abs(x)>70)&(np.abs(x)<310); print(f'{lo}-{hi} MeV tags/s %.2f'%(len(T)/live),{KN[a]:'%.3f/s = %.2f %%'%(((on&(k==a)).sum()-F*(of&(k==a)).sum())/live,100*((on&(k==a)).sum()-F*(of&(k==a)).sum())/len(T)) for a in range(4)})
    if lo==3:
        y=np.array([((on&(k==a)).sum()-F*(of&(k==a)).sum()) for a in range(4)]); json.dump(dict(live=live,tags=len(T),part=y.tolist(),err=[(on&(k==a)).sum()**.5 for a in range(4)]),open('cos.json','w')); print('dt shape P',np.histogram(x[k<2],np.arange(-30,31,3))[0],'W',np.histogram(x[k>1],np.arange(-30,31,3))[0]); print('tags per bar',np.bincount(C[T],minlength=8)/live); print('P partner energy',np.histogram(d['E'][j[on&(k<2)]],[.5,1,2,3,5,8,12,20,50])[0])
