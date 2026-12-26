"""tail.py -- is the tail of the A-C opening angle (110-150 deg) also low in the side band (30-60 mm from the axis)? Side band shape: crossing electrons of Geant4 with the smearing of cross.py; data minus nothing (unrelated and cosmics listed). -> prints"""
from lib import *; from cross import g4,smear,LIVE,BOFF
d=load(); d=d[(d.w>=0)].drop_duplicates(['run','sub','pid','inn','off']); q=d[d.pair=='AC']; o=pd.read_parquet('cache/pairs_off.parquet'); o=o[o.pair=='AC']; b=(o.doca<20)&(o.vy.abs()<45); L=sum(LIVE)/BOFF; J=g4('[wp][al]?.parquet')
for sm in (.055,.065,.075):
    op,gs,gb,gw,gk=smear(J,sm)
    for nm,m,gm,om in (('signal',q.sig,gs,b&(o.vax<20)),('side',q.sb,gb,b&o.vax.between(30,60))):
        r=[]
        for lo,hi in ((100,150),(150,160),(160,170),(170,180)):
            n=(q.inn&m&(q.open>lo)&(q.open<=hi)).sum(); u=(q.off&m&(q.open>lo)&(q.open<=hi)).sum()*16/450; c=(om&(o.open>lo)&(o.open<=hi)).sum()*L; r.append((n,round(u,1),round(c,1),gw[gm&(op>lo)&(op<=hi)].sum()/gw[gm].sum()))
        T=sum(x[0]-x[1]-x[2] for x in r); print(sm,nm,[(x[0],x[1],x[2],'pred %.1f'%(x[3]*T+x[1]+x[2])) for x in r])
