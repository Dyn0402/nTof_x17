"""walleff.py -- wall efficiency of an arm from particles that fire the opposite arm (plastic > .5 and wall > .3 MeV) and the arm's plastic in 3-9 MeV: cosmics without beam, late 12B (cosmics removed), simulated 12B mixture -> walleff.csv"""
from lib11 import *; R=[]
s=[x for x in SETS['prod'] if os.path.exists(f'run/q_{x}.json')]; D,Q,nb,_=load(SETS['prod']); C,Lc=cosm(); L=D[(D.t>42)&(D.t<79)]; f=nb*.037/Lc; H=pd.read_csv('comp.csv').iloc[0]
Sm={c:sim(c,nr=10) for c in('caps',*CARB)}
def sel(d,a,lo=3,hi=9): return d[(d['pop']>.5)&(d.wop>.3)&(d.E>lo)&(d.E<hi)&((d.bar//2==a) if a>=0 else True)]
for a in(-1,0,1,2,3):
    c=sel(C,a); l=sel(L,a); pc=(c.gE>WT).mean(); n=len(l)-f*len(c); k=(l.gE>WT).sum()-f*(c.gE>WT).sum(); num=den=0
    for x in Sm:
        d,N=Sm[x]; q=sel(d,a); w=H[x] if x!='caps' else H.caps; num+=w*q.w[q.gE>WT].sum()/N; den+=w*q.w.sum()/N
    R.append(dict(arm='all' if a<0 else 'ABCD'[a],cosmic=pc,e_cosmic=(pc*(1-pc)/max(len(c),1))**.5,n_cos=len(c),late=k/n,e_late=np.sqrt(max(k/n*(1-k/n),.01)*len(l))/n,n_late=n,sim=num/den,rate_late=n/Q/ex(42,79),rate_sim=den,single_end_late=((l.gE>WT)|(l.g1>6)).mean()))
R=pd.DataFrame(R); R['data_over_sim']=R.late/R.sim; R.to_csv('walleff.csv',index=False); print(R.round(3).to_string())
# what the class without wall would need
print('needed loss if the no-wall class were capsule electrons: %.3f'%(46.1/133.3))
