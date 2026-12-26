"""g4sel.py -- Geant4 capture tracks with own-arm trigger, |tan| < 0.5 -> cache/g4sel_*.parquet with weight w = tracks per nominal pulse and dca to the capsule axis"""
import json,numpy as np,pandas as pd,sys
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/yields'); import lib as Y
CAPX=dict(lib=(0,0,0,0),drawn=(0,0,0,0),moved=(-12.2,-5.7,-.082,.097))
for nm in ('lib','drawn','moved'):
    d=pd.read_parquet(f'cache/g4cap_{nm}.parquet'); N=json.load(open(f'cache/g4cap_{nm}.json'))['N']; w=d.weight if 'weight' in d else 1.; d['w']=w*Y.Nn(1e-3,2.)/N
    x,z,tx,tz=CAPX[nm]; P=d[['gx0','gy0','gz0']].to_numpy(float); D=d[['px0','py0','pz0']].to_numpy(float); D=D/np.linalg.norm(D,axis=1)[:,None]; A=np.array([tx,1,tz]); A=A/np.linalg.norm(A); W=P-np.array([x,-35. if nm=='moved' else 0,z]); n=np.cross(D,A); d['dca']=abs((W*n).sum(1))/np.linalg.norm(n,axis=1)
    d['g']=(d.tu.abs()<.5)&(d.tv.abs()<.5); q=d[d.trig&d.g].sort_values('ke0',ascending=False).drop_duplicates(['file','event','a']).copy(); q['ms']=Y.t_of_E(q.neutron_E_eV); q.to_parquet(f'cache/g4sel_{nm}.parquet')
    for a in 'AC':
        u=q[q.a==a]; e=lambda m:'%.3f+-%.3f'%(u.w[m].sum(),(u.w[m]**2).sum()**.5); al=u.cap.astype(str).str.contains('wall'); print(nm,a,'n',len(u),'tracks/pulse all',e(u.w>0),'capsule dca<30',e(u.dca<30),'near',e(u.dca.between(30,60)),'far',e(u.dca>60),'| captured in capsule walls: dca<30',e(al&(u.dca<30)),'far',e(al&(u.dca>60)),'| 5-7 ms capsule',e((u.dca<30)&u.ms.between(5,7)),'dca med',u.dca.median().round(1))
