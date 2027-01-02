"""simtab.py -- response of each place of birth: plastic pulses per 1000 decays by band and own wall, P(wall), partners, liquid -> simtab.csv"""
from lib11 import *; R=[]
for c in TG:
    d,N=sim(c)
    for lo,hi in BANDS+[(3,9),(3,7)]:
        x=d[(d.E>lo)&(d.E<hi)]; w=x.gE>WT; nn=x.w.sum(); pp=sum((x[k]>.5)*x.w for k in('pop','pn0','pn1')).sum()+sum((x[k]>.3)*x.w for k in('wop','wn0','wn1')).sum()
        R.append(dict(cls=c,band=f'{lo}-{hi}',n0=1e3*x.w[~w].sum()/N,n1=1e3*x.w[w].sum()/N,P=x.w[w].sum()/nn,partners=100*pp/nn,liq1=(x.w*(x.liq>1))[~w].sum()/max(x.w[~w].sum(),1e-9),liq3=(x.w*(x.liq>3))[~w].sum()/max(x.w[~w].sum(),1e-9),N=N))
R=pd.DataFrame(R); R.to_csv('simtab.csv',index=False); print(R.round(3).to_string())
