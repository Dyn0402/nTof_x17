"""captab.py -- captures per nominal pulse at 1-20.3 ms by element, and the soft and hard plastic counts they make, from room's stored runs (own loop over the tallies, weights of ref3/room2/sim.py; counts from ref3's sim_*.npz with the measured resolution). -> captures.csv, counts_G4.csv"""
import csv,gzip,os,sys,numpy as np,pandas as pd; from collections import defaultdict
P='/media/ucla/work/ntof_pass2/holistic3/'; exec(open(P+'ref3/room2/sim.py').read().split("R='../../room/'")[0].split('"""',2)[2]); R=P+'room/'; T=defaultdict(float); S=defaultdict(float)
for s,d,sub in (('jn','july','july'),('b4h','var2','var2'),('w20','wrap','wrap')):
    J=[l.split() for l in open(f'{R}condor/{sub}.sub')]; J=[f for f in J if len(f)==8 and f[1].isdigit() and f[0].rsplit('_',2)[0]==s and os.path.exists(f'{R}eos/{d}/{f[0]}_tally.csv.gz')]; tot=defaultdict(int)
    for f in J: tot[f[3],f[4]]+=int(f[1])
    for f in J:
        w=N(float(f[3]),float(f[4]))/tot[f[3],f[4]]
        for r in csv.DictReader(gzip.open(f'{R}eos/{d}/{f[0]}_tally.csv.gz','rt')):
            b=int(r['tb'])
            if r['kind']=='1' and 25<=b<=35: u=w*float(r['n'])*(.45 if b==35 else 1); T[s,int(r['Z']),'setup' if r['tag']=='setup' else 'room']+=u
C=pd.Series(T).unstack(-1).fillna(0); C['all']=C.sum(axis=1); C.index.names=['set','Z']; C.to_csv(P+'xs/cap/captures.csv'); sys.path.insert(0,P+'../holistic2/escale'); import ll; from ll import smear; B=pd.read_csv(ll.H+'tables/plastic.csv').set_index('bar'); O=defaultdict(float); rng=np.random.default_rng(3); bins=dict(soft=(1,1.75),hard=(3,7))
for s in ('jn','b4h','w20'):
    x=dict(np.load(P+f'ref3/room2/sim_{s}.npz')); q=(x['t']>1.0079e6)&(x['t']<20.277e6)&(x['kind']!=3)
    for b in ll.BARS:
        m=q&(x['arm']=='DBAC'.index(b[0]))&(x['bar']==int(b[1])-1)
        for _ in range(5):
            e=smear(x['e'][m],rng.normal(size=m.sum()),B.a[b],B.b[b])
            for w,(lo,hi) in bins.items():
                k=(e>lo)&(e<hi)
                for kd,Z,ww in zip(x['kind'][m][k],x['Z'][m][k],x['w'][m][k]): O[s,('cap','ninel')[0] if kd==1 else 'kind%d'%kd,Z,w]+=ww/5
D=pd.Series(O).unstack(-1).fillna(0); D.index.names=['set','kind','Z']; D.to_csv(P+'xs/cap/counts_G4.csv')
for s in ('jn','b4h','w20'): print(s,'captures',C.loc[s].sort_values('all',ascending=False).head(18).round(0).astype(int).to_string()); q=D.loc[s].sort_values('hard',ascending=False); print(q.head(20).round(1).to_string()); print('sum',q.sum().round(1).to_dict())
