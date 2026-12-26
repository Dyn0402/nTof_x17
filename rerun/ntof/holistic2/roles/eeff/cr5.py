"""cr5.py -- variations of the crossing-electron efficiency in slices where the blocked channels cost < 2 %: which part of the remaining loss is the method, which the chamber?"""
from lib import *; import cr3; from cr3 import *
cr3.RR=cr3.ratio(); base=load(40,150); near=load(-40,150); both=pd.concat([base,near]); rng=np.random.default_rng(3)
def ev(d,p,a,c,lo,hi,kf=1.):
    g=d[(d.probe==p)&(d.ms>=lo)&(d.ms<hi)&(d.ded==bool(c) if c<2 else True)]; f=fmix(g,rng); k=f/(1-f)*kf; return eff(counts(g,a),k/(1+k))
med={'A':161,'C':250}
V={'far':base,'near':near,'far+near':both,'dd<70':load(40,70),'pm high':both[both.pm>both.probe.map(med)],'pm low':both[both.pm<=both.probe.map(med)],'very far >80':both[both.s.abs()>80],'tag wall seen':both[both.T_on],'|tan|<.25':both[(both.tanx.abs()<.25)&(both.tany.abs()<.25)],'|tan|>.25':both[(both.tanx.abs()>.25)|(both.tany.abs()>.25)],'centre |m|<100':both[(both.mx.abs()<100)&(both.my.abs()<100)],'k x 2':both,'k x 0':both,'even':both[both.si%2==0],'odd':both[both.si%2==1]}
R=[]
for nm,d in V.items():
    for p,a in (('A','C'),('C','A')):
        kf={'k x 2':2.,'k x 0':1e-6}.get(nm,1.); L=ev(d,p,a,2,30,76,kf); r=dict(v=nm,probe=p,late=round(L[2],3))
        for c,lo,hi in ((0,4,8),(0,8,11),(0,11,16),(1,10,13),(1,13,16),(2,16,25)):
            x=ev(d,p,a,c,lo,hi,kf); r[f'{"par ded all".split()[c]} {lo}-{hi}']=f'{x[2]/L[2]:.2f}+-{np.hypot(x[3]/L[2],x[2]*L[3]/L[2]**2):.2f}'
        R.append(r)
print(pd.DataFrame(R).sort_values('probe').to_string())
