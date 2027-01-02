"""gvar.py TARGET -- gain from the hydrogen edge with other windows and references; mean over bars"""
import sys; from common import *; import gain2
tg=sys.argv[1]; H=0; i0=64
for r in RUNS[tg]:
    try: z=np.load(f'e_{r}.npz'); H=H+z['H']; MV=z['MV']
    except Exception: pass
KK=[0,2,5,8,11,14,17]; 
for c in(0,1):
    for nm,w,(a,b) in(('base',(1.2,2.9),(19,23)),('1.4-2.6',(1.4,2.6),(19,23)),('1.5-3.2',(1.5,3.2),(19,23)),('ref 10-18 ms',(1.2,2.9),(24,26)),('ref 1.8-3.2 ms',(1.2,2.9),(18,20))):
        gain2.WN=w; o=[]
        for k in KK:
            x=np.array([gain2.scan(H[c,i,i0+8*k:i0+8*k+16].sum(0),H[c,i,i0+8*a:i0+8*b].sum(0),MV,BAR[i],RUNS[tg][0]) for i in range(8)]); o.append(np.nanmedian(x[:,0]))
        print(tg,c,nm,dict(zip(TB[KK].round(0),np.round(o,3))),flush=True)
