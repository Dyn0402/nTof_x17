"""phase.py -- digitise.py looks up dt_xy with the phase difference of the overlay trigger (-4, +2); the bundles hold other keys (A -5, 1; C -1, 5), so every simulated event got the fallback -18.8 ns. True difference = t0 pin x - t0 pin y. Does the simulated efficiency depend on it? Split by the phase class, simulation and data."""
from simsplit import *
for a in 'AC':
    E=pd.read_parquet(D+f'sim_events_{a}.parquet'); s=pd.read_parquet(D+f'sel_{a}.parquet',columns=['key','kind']); N=pd.read_parquet(D+f'truth_{a}.parquet').kind.value_counts(); E['wt']=E.kind.map(N/s.kind.value_counts()); L=pd.read_parquet(D+f'sim_legs_{a}.parquet'); f=L.drop_duplicates('key').set_index('key').cx.map(lambda c:json.loads(c)['ftst'])
    import glob; f=pd.concat([pd.read_parquet(x,columns=['key','ftst']) for x in glob.glob(D+f'out/{a}_*.parquet')]).drop_duplicates('key').set_index('key').ftst; E['f']=E.key.map(f); p=pd.read_parquet(H+'close/pairb_digi.parquet',columns=['arm','key','fm']); fm=p[p.arm==a].drop_duplicates('key').set_index('key').fm; E['two']=(E.nr>=2)&~(E.key.map(fm)>=.85); E['late']=E.f<=1
    for k in ('lone_p','pair'):
        q=E[E.kind==k]; print(a,k,{('diff -4' if l else 'diff +2'):('one %.4f±%.4f'%(g.nr.ge(1).mean(),np.sqrt(g.nr.ge(1).mean()*(1-g.nr.ge(1).mean())/len(g))),'two %.4f±%.4f'%(g.nr.ge(2).mean(),np.sqrt(g.nr.ge(2).mean()/len(g)))) for l,g in q.groupby('late')})
    for l,g in E.groupby('late'): w=g.wt[g.nr>=1].sum(); t=g[g.two]; print(a,'diff',-4 if l else 2,'second-track fraction 1e5: %.1f ± %.1f'%(1e5*t.wt.sum()/w,1e5*np.sqrt((t.wt**2).sum())/w))
    e=load(a); g=e.groupby(e.x_ftst<=1).two.agg(['sum','size']); print(a,'DATA',{(-4 if i else 2):'%.1f ± %.1f'%(r['sum']/r['size']*1e5,r['sum']**.5/r['size']*1e5) for i,r in g.iterrows()})
