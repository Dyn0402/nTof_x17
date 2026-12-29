"""nbtest.py -- neighbour pairs with the vertex 20-60 mm from the axis (outside the signal cylinder): data against the absolute two-electron model (12B + Al) -> nbtest3.csv"""
from model3 import *; from lib import load
def smear2(*a,**k):                                      # smear, with the ring 20-60 mm in `sb`
    import simlib; m=simlib.smear(*a,**k); return m
import simlib
src=open('simlib.py').read(); assert '(vax>30)&(vax<60)' in src
ns={}; exec(src.replace('(vax>30)&(vax<60)','(vax>20)&(vax<60)'),ns); import model3 as model2; model2.smear=ns['smear']; R=model2.build(); d=load(); d=d[d.w>=0].drop_duplicates(['run','sub','pid','inn','off']); ring=(d.doca<20)&(d.vy.abs()<45)&d.vax.between(20,60) if 'vax' in d else None
eff={a:min(EFFD[a]/(.82*R['share'][a]),1.) for a in 'ABCD'}; O=[]
for p in [p for p in PAIRS if p not in OPP]:
    T={k:[model2.twoe(R[k][0],R[k][1],R[k][2],x,y) for x,y in (p,p[::-1])] for k in ('b12','al')}
    for s in range(3):
        if 'D' in p and s<2: continue
        q=d[(d.w==s)&(d.pair==p)&ring]; e={}
        for k in T: e[k]=sum((SHB if k=="b12" else SHC)[x,s]*EE(x,s)*K[x,s]*eff[y]*m.w[m.sb].sum() for m,x,y in zip(T[k],p,p[::-1]))
        O.append(dict(pair=p,win='%d-%d'%TW[s],data=q.inn.sum(),unrelated=q.off.sum()*16/450,**e))
O=pd.DataFrame(O); O['ratio']=(O.data-O.unrelated)/(O.b12+O.al); O.to_csv('nbtest3.csv',index=False); print(O.round(2).to_string())
for nm,q in (('all',O),('without D',O[~O.pair.str.contains('D')]),('with D',O[O.pair.str.contains('D')]),('A,C with B, 8-26',O[O.win!='26-76'])): m=(q.b12+q.al).sum(); n=q.data.sum()-q.unrelated.sum(); print(f'{nm}: data {q.data.sum()} - {q.unrelated.sum():.1f}, model 12B {q.b12.sum():.1f} + Al {q.al.sum():.1f}; ratio {n/m:.2f} +- {np.sqrt(q.data.sum())/m:.2f}')
