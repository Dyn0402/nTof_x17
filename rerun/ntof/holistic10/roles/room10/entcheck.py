"""entcheck.py -- the ent flag (primary enters the capsule) for the new place, against the volume of the first interaction"""
import os,sys,glob,uproot,numpy as np,pandas as pd
sys.path.insert(0,'gitclone/scripts'); os.environ['MX17_CAPSULE_POSE']='-14.610,-35,-9.630,-0.061,0.148'; import thermal_accounting as T
b=['vtx_x','vtx_y','vtx_z','em_px','em_py','em_pz','neutron_E_eV','capture_vol','capture_proc','first_vol','first_proc','cap_x','cap_y','cap_z']
e=pd.concat([uproot.open(f)['EventTree'].arrays(b,library='pd') for f in sorted(glob.glob('eos/lib/*_t0.root'))]); E={k:e[k].to_numpy() for k in b[:6]}; r=T.gun_radius(E); old=np.hypot(e.vtx_x,e.vtx_z)
for k in ('capture_vol','capture_proc','first_vol','first_proc'): e[k]=[(v.decode() if isinstance(v,bytes) else str(v)).rstrip(chr(0)) for v in e[k]]
c=e.first_vol.str.startswith('He3'); print('events',len(e),'first interaction in the capsule',c.sum())
for R in(11.5,12.5,12.8): print(R,'new: in capsule and ent %.4f, elsewhere and ent %.4f'%((r[c]<R).mean(),(r[~c]<R).mean()),'| old definition %.4f %.4f'%((old[c]<R).mean(),(old[~c]<R).mean()))
print('radius of those missed at 12.5',np.sort(r[c&(r>=12.5)])[:10], (c&(r>=12.5)).sum()); print(e.capture_vol[c].value_counts().head(12))
