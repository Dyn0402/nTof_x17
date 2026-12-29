"""early.py -- diagnosis of the lack of A-C pairs at 129.1-164.5 deg at 8-26 ms: signal and side band, early and late, share of pairs below 164.5 deg; model with and without the Al cascade; even and odd runs -> early.csv"""
from model2 import *; from lib import load; from scipy.stats import poisson,fisher_exact
R=build(); d=load(); d=d[(d.w>=0)&(d.pair=='AC')].drop_duplicates(['run','sub','pid','inn','off']); J=R['X']; ac=J[~J.nbr].reset_index(drop=True); m=smear(ac,KIND,S0); O=[]; o=pd.read_parquet('cache/pairs_off.parquet'); o=o[o.pair=='AC']; bb=(o.doca<20)&(o.vy.abs()<45); o=o.assign(sig=bb&(o.vax<20),sb=bb&o.vax.between(30,60)); LO,CUT=129.1,164.5
for nm,sl in (('8-26',(0,1)),('26-76',(2,))):
    for r in ('sb','sig'):
        q=d[d.w.isin(sl)&d[r]]; n=lambda z,a,b:((z.open>a)&(z.open<=b)).sum(); f=sum(LIVE[s] for s in sl)/BOFF; row=dict(win=nm,reg=r)
        a,b=n(q[q.inn],LO,CUT),n(q[q.inn],CUT,180); ub=[n(q[q.off],*e)*16/450+n(o[o[r]],*e)*f for e in ((LO,CUT),(CUT,180))]; al=[0,0]
        for i,e in enumerate(((LO,CUT),(CUT,180))):
            for x,y in ('AC','CA'):
                z=twoe(R['al'][0],R['al'][1],R['al'][2],x,y,rep=2) if (x,y,'al') not in globals().setdefault('CC',{}) else CC[x,y,'al']; CC[x,y,'al']=z; ef=min(EFFD[y]/(.82*R['share'][y]),1.); al[i]+=sum((1-F12[s])*K[x,s] for s in sl)*ef*z.w[z[r]&(z.open>e[0])&(z.open<=e[1])].sum()
        sp={}
        for lab,f12 in (('mix',F12[sl[-1]] if nm=='26-76' else .52),('12B only',1.),('flat only',0.)):
            w=(ac.wt*spec(ac.T1.to_numpy(),f12)).to_numpy()[m.k]*m.w.to_numpy(); k=m[r].to_numpy(); sp[lab]=w[k&(m.open>LO)&(m.open<=CUT)].sum()/w[k&(m.open>CUT)].sum()
        X=max(b-ub[1]-al[1],0); row.update(seen_region=a,seen_above=b,ratio=(a-ub[0]-al[0])/X,e_ratio=np.sqrt(a+(a/b)**2*b)/X,al_region=al[0],bg_region=ub[0],**{f'mc_{q}':v for q,v in sp.items()}); O.append(row)
O=pd.DataFrame(O); O.to_csv('early.csv',index=False); print(O.round(3).T.to_string())
q=d[d.sig&d.inn]; q=q[q.open>LO]; print('signal, early/late x below/above 164.5, all runs',[[((q.w<2)&(q.open<=CUT)).sum(),((q.w<2)&(q.open>CUT)).sum()],[((q.w==2)&(q.open<=CUT)).sum(),((q.w==2)&(q.open>CUT)).sum()]],'Fisher p',fisher_exact([[((q.w<2)&(q.open<=CUT)).sum(),((q.w<2)&(q.open>CUT)).sum()],[((q.w==2)&(q.open<=CUT)).sum(),((q.w==2)&(q.open>CUT)).sum()]])[1])
for h in (0,1): z=q[q.run%2==h]; print('odd' if h else 'even',[(int(((z.w<2)==e)[z.open<=CUT].sum()),int(((z.w<2)==e)[z.open>CUT].sum())) for e in (True,False)])
