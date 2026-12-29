"""dr.py -- double ratio of hard plastic pulses .6-4 ms over 4-20 ms between two 3He runs, by bar; constant and 12B part taken out with 32-79 ms (tau 29.14 ms, constant from the same window neglected -> both variants)"""
import numpy as np
D='/media/ucla/work/ntof_pass2/holistic3/'; ex=lambda a,b:np.exp(-a/29.14)-np.exp(-b/29.14)
def rd(kind,r,b,th):
    if kind=='f':
        z=np.load(D+f'flight/d/f_{r}.npz'); H=z['H_PSS'+b[0]+'_'+b[1]].sum(0); T=z['TE']/1e3/1e3; k=np.searchsorted(z['AE'],th*.999)
    else:
        z=np.load(D+f'ref3/room2/r_{r}.npz'); H=z['H_'+b]; T=z['TE']; k=np.searchsorted(z['AE'],th*.999)
    c=lambda a,b_: H[slice(*np.searchsorted(T,[a,b_]))][:,k:].sum()
    l=c(32,79); s=l/ex(32,79); e,m=c(.6,4)-s*ex(.6,4),c(4,20)-s*ex(4,20); return e/m,np.sqrt(c(.6,4)/e**2+(c(4,20)+l*(ex(4,20)/ex(32,79))**2)/m**2)
for lab,(ka,a),(kb,b) in(('224672 / 224570',('f','224672'),('f','224570')),('224570 / 224457',('r','224570'),('r','224457'))):
    for th in(66,107,173):
        o=[]
        for bar in [x+y for x in'ABCD' for y in'12']:
            try: p,ep=rd(ka,a,bar,th); q,eq=rd(kb,b,bar,th)
            except Exception as e: print(repr(e)[:80]); continue
            o.append((bar,p/q,p/q*np.hypot(ep,eq)))
        r=np.array([x[1] for x in o]); w=np.array([1/x[2]**2 for x in o]); m=(r*w).sum()/w.sum(); print(lab,f'> {th} mV',' '.join(f'{x[0]} {x[1]:.3f}' for x in o),f'| mean {m:.4f} +- {w.sum()**-.5:.4f} (stat), scatter of bars {r.std(ddof=1):.3f}, error of mean {r.std(ddof=1)/len(r)**.5:.4f}')
