"""zero2.py -- windows WITHOUT protons inside beam runs: triggers, wall singles (>=15, >=40 mV) and plastic singles (>=50 mV) against the time since the last pulse; fits rate = c + sum_k A_k * (activity index of lifetime k) -> zero_table.csv, fig_afterpulse.png"""
from lib import *; import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
TAU={'8Li':1.2117,'16N':10.29,'11Be':19.85,'28Al':194.5}; rows=[]
for f in sorted(glob.glob(D+'z2/zero_*.npz')):
    r=int(f[-10:-4]); z=np.load(f); P=z['P']; o=np.argsort(z['pk_BunchNumber']); pb,pt,pq=z['pk_BunchNumber'][o],z['pk_psTime'][o]/1e9,z['pk_PulseIntensity'][o]; T=trig(P,dt=[36.5,31.3,33.8,31.4]); g=(pq>1e11)&(pt>1e18/1e9*0+1); lt=pt[g]; lq=pq[g]/7e12; o=np.argsort(lt); lt,lq=lt[o],lq[o]; t0=pt[pt>0].min()
    for i,b in enumerate(z['bunches']):
        k=np.searchsorted(pb,b); t=pt[k]
        if t<=0: continue
        j=np.searchsorted(lt,t); d=dict(run=r,b=b,gap=t-lt[j-1] if j else np.nan,tr=t-t0,n=(T['b']==b).sum() if len(T) else 0,w15=z['WBN'][:,0,i].sum(),w40=z['WBN'][:,1,i].sum(),p50=z['PBN'][:,:,i].sum())
        for n,ta in TAU.items(): d[n]=(lq[:j]*np.exp(-(t-lt[:j])/ta)).sum()
        rows.append(d)
G=pd.DataFrame(rows); rt=G[G.n<=10].groupby('run').n.mean()/.08; print('runs left out, walls or plastics off (triggers < 10 Hz, cosmics are 23.5):',rt[rt<10].round(2).to_dict()); G=G[G.run.isin(rt[rt>=10].index)]; G.to_csv(D+'zero_table.csv',index=False)
if __name__=='__main__':
    G=G[(G.n<=10)&G.gap.notna()]; G=G[G.tr>600]; print(len(G),'windows from',G.run.nunique(),'runs (first 10 min of a run dropped: history unknown)')
    ed=[0,1.3,2.5,5,10,20,60,200,600,1e9]
    for lo,hi in zip(ed[:-1],ed[1:]):
        q=G[(G.gap>=lo)&(G.gap<hi)]; w=.08*len(q)
        if len(q): print(f'{lo}-{hi} s n {len(q)} triggers {q.n.sum()/w:.1f}+-{q.n.sum()**.5/w:.1f} Hz | wall>=15 mV {q.w15.sum()/w:.0f}+-{q.w15.sum()**.5/w:.0f}  >=40 mV {q.w40.sum()/w:.0f}+-{q.w40.sum()**.5/w:.0f} | plastic >=50 mV {q.p50.sum()/w:.0f}+-{q.p50.sum()**.5/w:.0f} Hz | idx 28Al {q["28Al"].mean():.1f}')
    for v in('n','w15','w40','p50'):
        y=G[v].values
        for ks in (['8Li'],['8Li','28Al'],['8Li','16N','28Al']):
            X=np.stack([np.ones(len(G))]+[G[k].values for k in ks],1)*.08; b=np.r_[y.mean()/.08,np.zeros(len(ks))]
            for _ in range(40): mu=np.maximum(X@b,.3); C=np.linalg.inv((X/mu[:,None]).T@X); b=C@((X/mu[:,None]).T@y)
            sc=max(1,(((y-mu)**2/mu).sum()/(len(y)-len(b))))**.5; print(v,'const %.1f'%b[0],{k:'%.2f+-%.2f Hz per nominal pulse'%(b[i+1],C[i+1,i+1]**.5*sc) for i,k in enumerate(ks)},'chi2/dof %.2f'%(sc**2))
