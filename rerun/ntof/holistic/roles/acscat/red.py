"""red.py <root> <out.parquet>: per (event, arm, track) crossing of a drift gap by any charged particle, with the arm's largest wall- and plastic-bar sums.  Same definitions as MX17_Full_Geant/scripts/same_arm_pairs.py, muons included."""
import sys,uproot,numpy as np,pandas as pd
BR=["eventID","trackID","parentID","armID","detType","particle","u","v","w","edep","ke","time","gx","gy","gz","px","py","pz","origin_vol","origin_proc","ox","oy","oz"]
f=uproot.open(sys.argv[1]); parts=[]; carry=None
for t in f['HitTree'].iterate(BR,library='np',step_size='150 MB'):
    det=t['detType'].astype(str); prt=t['particle'].astype(str); k=(prt!='gamma')&(prt!='neutron')&np.isin(det,['DriftGas','PlasticScint','BackScintL','BackScintR'])
    d=pd.DataFrame({c:t[c][k] for c in BR if c not in('detType','particle','origin_vol','origin_proc')}); d['det']=pd.Categorical(det[k]); d['prt']=pd.Categorical(prt[k]); d['ov']=pd.Categorical(np.char.rstrip(t['origin_vol'][k].astype(str),'\x00')); d['op']=pd.Categorical(np.char.rstrip(t['origin_proc'][k].astype(str),'\x00')); parts.append(d)
from pandas.api.types import union_categoricals
H=pd.concat([p.assign(**{c:p[c].astype(str) for c in('det','prt','ov','op')}) for p in parts],ignore_index=True)
H=H[H.time<1e4] if len(sys.argv)<4 else H
S=H[H.det!='DriftGas'].copy(); S['chan']=np.where(S.det=='PlasticScint',np.clip((S.u+250.)//25.,0,19),np.where(S.det=='BackScintL',20,21)); g=S.groupby(['eventID','armID','chan']).edep.sum().reset_index(); isp=g.chan>=20
bw=g[~isp].groupby(['eventID','armID']).edep.max().rename('wall_bar_eV'); bp=g[isp].groupby(['eventID','armID']).edep.max().rename('plas_bar_eV')
D=H[H.det=='DriftGas'].sort_values(['eventID','armID','trackID','time'],kind='stable'); key=['eventID','armID','trackID']
L=D.groupby(key).agg(n_steps=('edep','size'),edep_eV=('edep','sum'),w_min=('w','min'),w_max=('w','max')).join(D.groupby(key).first()[['parentID','prt','op','ov','ox','oy','oz','u','v','w','gx','gy','gz','px','py','pz','ke','time']]).reset_index(); L=L[L.n_steps>=3]
S['et']=S.edep*S.time; q=S[S.det=='PlasticScint'].groupby(['eventID','armID'])[['et','edep']].sum(); tw=(q.et/q.edep).rename('t_wall'); L=L.join(tw,on=key[:2])
L=L.join(bw,on=key[:2]).join(bp,on=key[:2]).rename(columns=dict(eventID='event',armID='arm',trackID='track',parentID='parent',prt='particle',u='u0',v='v0',w='w0',gx='gx0',gy='gy0',gz='gz0',px='px0',py='py0',pz='pz0',ke='ke0')); L[['wall_bar_eV','plas_bar_eV']]=L[['wall_bar_eV','plas_bar_eV']].fillna(0.); e=f['EventTree'].arrays(['eventID','inv_mass','neutron_E_eV','vtx_x','vtx_y','vtx_z'],library='pd').rename(columns=dict(eventID='event',inv_mass='wt',neutron_E_eV='T')).drop_duplicates('event'); e['wt']=np.floor(e['T']/100)/1e6; e['T']=e['T']%100; L=L.merge(e,on='event'); L.to_parquet(sys.argv[2],index=False); print(sys.argv[1],'events','ok' if any(k.startswith('EventTree') for k in f.keys()) else 'CRASHED (events before the crash are used)','rows',len(L))
