"""g4cap.py -- Geant4 captures (parts_lib, 5e9 neutrons 1 meV-2 eV, capsule at the drawn place) reduced to one electron track per event and arm with own-arm trigger; also the small sample at the measured pose. -> cache/g4cap_{lib,moved,drawn}.parquet"""
import glob,json,numpy as np,pandas as pd; from sept26_prelim_analysis.same_chamber_g4 import frame; import scint_cal as S
D='/media/ucla/work/ntof_pass2/g4lib2/'; AR={0:'D',1:'B',2:'A',3:'C'}; rng=np.random.default_rng(5)
C=['event','arm','track','w_min','w_max','particle','cap','ent','ox','oy','oz','gx0','gy0','gz0','px0','py0','pz0','ke0','wall_bar_eV','plas_bar_eV','neutron_E_eV']
for nm,pat in (('lib','parts_lib'),('moved','parts_pose_cap_moved'),('drawn','parts_pose_cap_drawn')):
    F=sorted(glob.glob(D+pat+'/*.parquet')); X=pd.read_parquet(F[0]); fr={a:frame(X,a)[0] for a in range(4)}; O=[]; N=0; c=C+(['weight'] if 'weight' in X else [])
    for i,f in enumerate(F):
        N+=json.load(open(f[:-8]+'.json'))['C']['N.sim']; d=pd.read_parquet(f,columns=[x for x in c if x in X]); d=d[(d.w_max-d.w_min>=20)&d.particle.isin(['e-','e+'])]; o=[]
        for a in range(4):
            q=d[d.arm==a].copy(); v=np.c_[q.px0,q.py0,q.pz0]@fr[a].T; q['tu'],q['tv']=v[:,0]/v[:,2],v[:,1]/v[:,2]; o.append(q)
        O.append(pd.concat(o).assign(file=i))
    d=pd.concat(O,ignore_index=True); d['a']=d.arm.map(AR); p=np.zeros(len(d)); ok=np.zeros(len(d),bool)
    for a in 'ABCD':
        for br in (0,1):
            m=(d.a==a).to_numpy()&(rng.random(len(d))<(.5 if br==0 else 1.))&(p==0); mv=S.smear_mV(d.plas_bar_eV[m]/1e6,f'{a}{br+1}',rng); w=S.smear_wall_mV(d.wall_bar_eV[m]/1e6,f'{a}2',rng); ok[m]=(mv>S.edge(f'{a}{br+1}'))&(w>S.edge(f'W{a}2')); p[m]=np.maximum(S.plastic_MeV(mv,f'{a}{br+1}')[0],1e-6)
    d['trig']=ok; d['P']=p; d.attrs={}; d.to_parquet(f'cache/g4cap_{nm}.parquet'); json.dump(dict(N=N),open(f'cache/g4cap_{nm}.json','w')); print(nm,len(F),N,len(d),'trig',ok.sum(),d.cap.astype(str).value_counts().head(8).to_dict(),'weight' in d)
