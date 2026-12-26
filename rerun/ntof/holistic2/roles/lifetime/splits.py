"""splits.py -- the final configuration split by arm, bar, period, intensity, energy, parity -> splits.csv (blinded)"""
from main12b import *
rows=[]; r=d.R.run.to_numpy(); n=len(r); o=np.argsort(r); th=[np.isin(np.arange(n),o[i*n//4:(i+1)*n//4]) for i in range(4)]
S_=[('all',{},None)]+[('arm '+'ABCD'[a],dict(bars=[2*a,2*a+1]),None) for a in range(4)]+[('bar '+'ABCD'[b//2]+str(b%2+1),dict(bars=[b]),None) for b in range(8)]+[(f'runs {r[o[i*n//4]]}-{r[o[min((i+1)*n//4,n)-1]]}',{},th[i]) for i in range(4)]+[('even runs',{},ev),('odd runs',{},od),('parasitic',dict(cls=(0,)),None),('dedicated',dict(cls=(1,)),None)]
def sl(s,k): # slow activity scales with the share of the bars
    return (s[0]*len(k['bars'])/8,s[1]*len(k['bars'])/8) if 'bars' in k else s
def add(kind,lab,o): rows.append(dict(sample=kind,split=lab,tau=bl(o['tau']),err=o['err'],chi2=o['chi2'],ndf=o['ndf'],extra=o['p'][3],n=o['p'][4]*5 if kind[0]=='L' else 0))
for lab,k,rr in S_:
    add('L',lab,L_(T0L,runs=rr,slow=sl(slow(L),k),**k)); add('H',lab,H_(T0H,runs=rr,slow=sl(slow(H),k),**k))
for E in((3.3,3.8),(3.8,4.5),(4.5,5.5),(5.5,6.5),(6.5,7.5),(7.5,8.5)): add('L',f'{E[0]}-{E[1]} MeV',L_(T0L,E=E,slow=(slow(L)[0]*.25,slow(L)[1]*.25)))
for E in((8.,9.),(8.5,10.),(9.,13.),(10.,13.)): add('H',f'{E[0]}-{E[1]} MeV',H_(T0H,E=E,slow=(slow(H)[0]*.5,slow(H)[1]*.5)))
R=pd.DataFrame(rows); R.to_csv('splits.csv',index=False); print(R.round(3).to_string())
def cc(g): w=1/g.err**2; m=(g.tau*w).sum()/w.sum(); return f'{m:.3f} +- {w.sum()**-.5:.3f} chi2 {(((g.tau-m)/g.err)**2).sum():.1f}/{len(g)-1}'
for s in 'LH':
    g=R[R['sample']==s]
    for nm,q in(('arms',g.split.str.startswith('arm')),('bars',g.split.str.startswith('bar')),('periods',g.split.str.startswith('runs ')),('parity',g.split.isin(['even runs','odd runs'])),('intensity',g.split.isin(['parasitic','dedicated'])),('energy',g.split.isin(['3.3-3.8 MeV','3.8-4.5 MeV','4.5-5.5 MeV','5.5-6.5 MeV','6.5-7.5 MeV'] if s=='L' else ['8.5-10.0 MeV','10.0-13.0 MeV']))): print(s,nm,cc(g[q]))
