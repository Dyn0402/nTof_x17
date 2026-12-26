"""cr4.py -- is a lost early crosser a lost track or a scattered one?  distance between prediction and nearest probe track, matched place, randoms subtracted in fractions; and the share without ANY probe track"""
from lib import *; import cr3
cr3.RR=cr3.ratio(); d=cr3.load(40); r=d.arm.map({a:cr3.RR[a][0] for a in 'AC'}); d['w']=np.where(d.tin,1.,np.where(d.tlt,-r,0)); d=d[d.P_on&(d.w!=0)]
b=[0,10,20,30,50,70,100,150,400]; T=[(3,8),(8,12),(12,18),(18,30),(30,76)]
for p in 'AC':
    for c in (0,1):
        for lo,hi in T:
            g=d[(d.probe==p)&(d.ded==bool(c))&(d.ms>=lo)&(d.ms<hi)]; n=g.w.sum(); h=np.histogram(g.dd.fillna(1e4),b,weights=g.w)[0]/n; print(p,'ded' if c else 'par',lo,hi,'N %.0f'%n,' '.join(f'{v:.2f}' for v in h),'none %.2f'%(1-h.sum()),'q80 tan %.2f'%np.hypot(g.tanx,g.tany).median(), 'pm %.0f pw %.0f'%(g.pm.median(),g.pw.median()))
