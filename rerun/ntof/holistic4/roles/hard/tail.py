"""tail.py -- pulses above 6 MeV per bar, per run and target, 1-11 ms and 11-20; tail without target: 12B, cosmic or wide response? """
from lib import *; E=[1,1.75,3,4,5,6,7,8,9,11,13]
np.set_printoptions(linewidth=200,precision=3,suppress=True)
for p in('none','B4C','3He'):
    for r in RUN[p]:
        for sub in(False,):
            d,v=cube(p,[1.0079,11.],E,sub=sub,runs=[r]); print(p,r); 
            for i,b in enumerate(BARS): print('  ',b,'gain mV at 5 MeV %.0f'%mv(np.array([5.]),GN[p,b]*P.k[b],P.c[b]*GN[p,b])[0],d[i,0],)
d,v=cube('none',[1.0079,2,4,7,11,20],[6,7,8,9,11,13],sub=False); ms=np.diff([1.0079,2,4,7,11,20]); print('none, per ms, A1A2B2 6-7 7-8 8-9 9-11 11-13'); print(d[[0,1,3]].sum(0)/ms[:,None])
d,v=cube('prod',[60,70,79],[6,7,8,9,11,13],sub=False); print('prod late per ms'); print(d[[0,1,3]].sum(0)/np.array([10,9])[:,None])
print(BARS,GN.unstack(0).round(2))
