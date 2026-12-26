"""splits2.py -- final configuration (lp.py) split by arm, bar, period, intensity, energy, parity; the common error of the 8Li constant is left out so that the parts can be compared -> splits.csv"""
import sys; from lp import *
T0=float(sys.argv[1]) if len(sys.argv)>1 else 20.; r=d.R.run.to_numpy(); o=np.argsort(r); n=len(r); th=[np.isin(np.arange(n),o[i*n//4:(i+1)*n//4]) for i in range(4)]; rows=[]
def sh(E): b=lambda E:(lambda g:(g['n']-g['cos']).sum())(get(E,t0=40.)); return b(E)/b(L)
def f(kind,lab,runs=None,E=L,share=1.,**k):
    g=get(E,t0=T0,runs=runs,**k); s=slow(L,g); x=[one(T0,m_,g=g,s=(s[0]*share,0.)) for m_ in(False,True)]; t=(x[0]['tau']+x[1]['tau'])/2; rows.append(dict(kind=kind,part=lab,tau=t,err=(x[0]['err']+x[1]['err'])/2,chi2=x[0]['chi2'],ndf=x[0]['ndf'],n=x[0]['n']))
f('all','all')
for a in range(4): f('arm','ABCD'[a],bars=[2*a,2*a+1],share=.25)
for b in range(8): f('bar','ABCD'[b//2]+str(b%2+1),bars=[b],share=.125)
for i in range(4): f('period',f'{r[o[i*n//4]]}-{r[o[min((i+1)*n//4,n)-1]]}',runs=th[i])
f('parity','even',runs=ev); f('parity','odd',runs=od); f('intensity','parasitic',cls=(0,)); f('intensity','dedicated',cls=(1,))
for E in((3.3,3.8),(3.8,4.5),(4.5,5.5),(5.5,6.5),(6.5,7.5)): f('energy',f'{E[0]}-{E[1]} MeV',E=E,share=sh(E))
old=set(np.loadtxt('runs_before_paritytest.txt',dtype=int)); nw=~np.isin(r,list(old))
if nw.sum()>3: f('parity, new runs','even',runs=nw&ev); f('parity, new runs','odd',runs=nw&od); f('parity, first 56 runs','even',runs=~nw&ev); f('parity, first 56 runs','odd',runs=~nw&od)
R=pd.DataFrame(rows); R.to_csv(f'splits_{T0:.0f}.csv',index=False); print(R.round(3).to_string())
for k,g in R.groupby('kind'): w=1/g.err**2; mu=(g.tau*w).sum()/w.sum(); c=(((g.tau-mu)/g.err)**2).sum(); print(f'{k:24s} {mu:.3f} +- {w.sum()**-.5:.3f}  chi2 {c:.1f}/{len(g)-1}')
