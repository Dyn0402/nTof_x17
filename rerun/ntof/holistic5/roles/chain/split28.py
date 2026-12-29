"""split28.py -- prompt aluminium-capture pulses (kind 1, Z 13) by capture time and delay, near parts, all times; transfer to 28Al -> split28.csv
A 28Al nucleus made in volume v at (E0,t) has the same later efficiency, so the shares of 28Al pulses follow the shares of captures weighted with the efficiency of the volume; the shares are taken from the prompt pulses of the same captures."""
import sys,os,numpy as np,pandas as pd,uproot
from collections import defaultdict
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic3/room'); import ana
R='/media/ucla/work/ntof_pass2/holistic3/room/'
for s,d,sub in (('nph','nplate','nplate'),('npn','nplate','nplate'),('b4n','b4n','b4n')):
    J={t:j for t,j in ana.jobs([R+f'condor/{sub}.sub']).items() if t.startswith(s+'_') and os.path.exists(R+f'eos/{d}/{t}_clu.root')}
    n=defaultdict(int); O=[]
    for j in J.values(): n[j['lo']]+=j['n']
    for t,j in J.items():
        a=uproot.open(R+f'eos/{d}/{t}_clu.root')['clu'].arrays(['t','p','g','l','kind','Z','A','vol','arm','E0','En','st','x','y','z'],library='np'); k=(a['kind']!=3)&(a['p'].max(1)>.4)
        q=pd.DataFrame({c:a[c][k] for c in('t','l','kind','Z','A','vol','arm','E0','En','st','x','y','z')}); q[['p0','p1']]=a['p'][k]; q['gm']=a['g'][k].max(1); q['w']=ana.npulse(j['lo'],j['hi'])/n[j['lo']]; q['lo']=j['lo']; O.append(q)
    O=pd.concat(O); O.to_parquet(f'prompt_{s}.parquet'); ms=O.st/1e6; dl=ms-72.2985*19.5/np.sqrt(O.E0)*1e-3; O=O.assign(cls=np.select([(O.E0<2)&(dl<1),(O.E0<2)&(dl>=1),(O.E0>=2)&(ms<1),(O.E0>=2)&(ms>=1)],['beam<2eV direct','beam<2eV wandered','beam>2eV capture <1ms','beam>2eV capture >1ms'],''))
    for lab,m in(('Al >1 MeV',(O.kind==1)&(O.Z==13)&(O[['p0','p1']].max(axis=1)>1)),('Al 3-7',(O.kind==1)&(O.Z==13)&(O[['p0','p1']].max(axis=1).between(3,7))),('H 1-2.5',(O.kind==1)&(O.Z==1)&(O[['p0','p1']].max(axis=1).between(1,2.5)))):
        g=O[m].groupby('cls').w.agg(['sum','size']); g['share']=g['sum']/g['sum'].sum(); print(s,lab,g.round(2).T.to_string())
