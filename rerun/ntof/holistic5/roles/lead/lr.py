"""lr.py -- likelihood ratio lead / no lead from the no-target pulses (kk.csv). Error model of the board: 25 % on the model (common to beam and edge), factor 1.5 on the size of the edge source, Geant4 counting. Also with a factor 2, and with 50 %"""
import numpy as np,pandas as pd; R=pd.read_csv('kk.csv').set_index(['src','cls','i']); rng=np.random.default_rng(3); N=400000
def S(s,c,w): q=R.loc[s].loc[c].loc[list(w)]; return q.n.sum(),(q.e**2).sum()**.5
o=[]
for wn,w in(('0.12-1.3 ms (blind)',(0,1,2)),('1.3-20 ms (seen)',(3,4))):
    for c in('hard','soft'):
        d,_=S('data none',c,w); b,be=S('MC none',c,w); Ks={'1':1.}
        for t in('3He','B4C'): Ks[t]=(S('data '+t,c,w)[0]-d)/(S('MC '+t,c,w)[0]-b)
        for k,K in Ks.items():
            for sm,se in((.25,1.5),(.25,2.),(.5,2.)):
                m={}
                for e in('lead','nolead'):
                    x,xe=S('MC edge '+e,c,w); p=K*(rng.normal(b,be,N)+x*np.exp(rng.normal(0,np.log(se),N))*(1+xe/x*rng.normal(size=N))); p=np.maximum(p,1); m[e]=np.mean(np.exp(-.5*(np.log(d/p)/sm)**2)/sm); m['p'+e]=K*(b+x)
                o.append(dict(window=wn,cls=c,K_from=k,K=round(K,2),model=sm,edge=se,data=round(d),lead=round(m['plead']),nolead=round(m['pnolead']),LR=m['lead']/m['nolead']))
o=pd.DataFrame(o); o['ln']=np.log(o.LR); o.round(3).to_csv('lr.csv',index=False); print(o.round(2).to_string(index=False))
