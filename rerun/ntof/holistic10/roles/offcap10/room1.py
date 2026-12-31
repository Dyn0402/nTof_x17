"""room1.py -- all tracked own-arm triggers of the full hall runs (ROOM1231 beam + edge, and the older 3He runs), smooth trigger probability, by region, on/off, arm; compared with the capture-photon runs"""
import sys,os,glob,numpy as np,pandas as pd,uproot; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic10/room10']; import ana10 as A
def tab(v):
    O=[]
    for s in('3He','E_3He'):
        a=A.SETS[v,s]; J={t:j for t,j in A.jobs(a[1]).items() if t.startswith(a[2]) and os.path.exists(a[0]+t+'_clu.root')}; n={}
        for j in J.values(): n[j['lo']]=n.get(j['lo'],0)+j['n']
        for t,j in J.items():
            x=uproot.open(a[0]+t+'_clu.root')['clu'].arrays(library='np'); m=np.flatnonzero((x['ntr']>0)&(x['t']>9e5)); 
            if not len(m): continue
            w=(A.ana.halo_n(j['opt'],j['lo'],j['hi']) if '--halo@' in j['opt'] else A.ana.npulse(j['lo'],j['hi']))/n[j['lo']]
            d=pd.DataFrame({k:x[k][m] for k in('ev','E0','arm','kind','Z','A','vol','x','y','z','tu','tv','u','v','ke','dca','ytr','t','En')}); d['w']=w; d['lo']=j['lo']; d['s']=s; d['tag']=t; d['g']=list(x['g'][m]); d['p']=list(x['p'][m]); q=pd.read_csv(a[0]+t+'_tally.csv.gz',usecols=['vol','name','tag'],keep_default_na=False).drop_duplicates('vol').set_index('vol'); d['name']=d.vol.map(q.name).fillna(''); d['vtag']=d.vol.map(q.tag).fillna(''); O.append(d)
    d=pd.concat(O,ignore_index=True); d['trig']=0.; r=np.random.default_rng(2)
    for i,a in enumerate('DBAC'):
        k=np.flatnonzero(d.arm==i); P,G=np.stack(d.p[k]).astype(float),np.stack(d.g[k]).astype(float); d.loc[k,'trig']=np.mean([np.asarray(A.sc.triggers(P,G,a,r,period='prod')[0]) for _ in range(20)],0)
    d['ms']=d.t/1e6+72.2985*19.5/np.sqrt(d.E0)*1e-3*(19.66/19.5-1); d['reg']=[A.REG[A.region(n,g)] if isinstance(A.region(n,g),int) else A.region(n,g) for n,g in zip(d['name'],d['vtag'])]; d['px']=d.u-239.6*d.tu; return d
if __name__=='__main__':
    for v in('new','old'):
        d=tab(v); med=d[(d.dca<20)&(d.name.str.startswith('He3Cap'))].groupby('arm').px.median(); print(v,med.to_dict()); d['px']-=d.arm.map(med); d['off']=d.px.abs()>40; d.drop(columns=['g','p']).to_parquet(A.H+f'holistic10/offcap10/room_{v}.parquet'); d['wt']=d.w*d.trig
        for lo,hi in((3,16),(1.05,26)):
            k=d[d.ms.between(lo,hi)&(d.kind!=3)]; f=lambda g:g.agg(w=('wt','sum'),e=('wt',lambda v:(v**2).sum()**.5),n=('trig','sum')); print(lo,hi); print(f(k.groupby(['off','arm'])).unstack('arm').round(3).to_string()); print(f(k.groupby(['off','kind'])).round(3).to_string())
        k=d[d.ms.between(3,16)&(d.kind!=3)]; print(f(k.groupby(['off','reg'])).round(3).to_string())
