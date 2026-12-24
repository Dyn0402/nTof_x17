"""absrate.py -- absolute rate test: Geant4 triggers and single tracks per bunch in 25-75 ms (he055e49, EAR2 Ph4 flux, 0.001-2 eV) against data"""
import sys,glob; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17')
import numpy as np,pandas as pd,uproot,pyarrow.parquet as pq
from sept26_prelim_analysis import capsule_pose as CP
v,e=uproot.open(CP.FLUX4)['h_flux_ear2'].to_numpy(); 
def N(lo,hi):
    a=np.clip(e[:-1],lo,hi); b=np.clip(e[1:],lo,hi); return (v*np.where(b>a,np.log(np.maximum(b,1e-12)/np.maximum(a,1e-12)),0)).sum()
tot=N(.001,2.); print('flux per nominal bunch 1 meV-2 eV',tot)
E=CP.window_energy; T=np.array([25,30,35,40,45,50,55,60,67,75.]); ed=np.array([E(t,t)[0] for t in T]); print('E edges meV',ed*1e3)
S=[]
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/g4_sim/same_arm/parts/*.parquet')):
    d=pq.read_table(f,columns=['event','arm','file','trig_arms','neutron_E_eV','w_min','w_max','cap','wall_eV','plas_eV'],filters=[('trig_arms','>',0)]).to_pandas(); S.append(d)
S=pd.concat(S); ev=S.drop_duplicates(['file','event']); print('trig events with a gap row',len(ev))
lep=S[(S.w_max-S.w_min)>=20]
rows=[]
for i in range(len(T)-1):
    lo,hi=ed[i+1],ed[i]; w=N(lo,hi)/(5e9*N(lo,hi)/tot)   # weight per simulated neutron = bunch flux / simulated
    k=lambda d:((d.neutron_E_eV>=lo)&(d.neutron_E_eV<hi)).sum()
    r=dict(ms=T[i],n_bunch=N(lo,hi),g4_trig=k(ev)*w)
    for a,c in ((2,'A'),(3,'C')): r['g4_'+c]=k(lep[lep.arm==a].drop_duplicates(['file','event']))*w; r['n'+c]=k(lep[lep.arm==a].drop_duplicates(['file','event']))
    rows.append(r)
R=pd.DataFrame(rows); print(R.round(4).to_string()); print(R.sum(numeric_only=True)); R.to_csv('/media/ucla/work/ntof_pass2/pair5/team/data/absrate_g4.csv',index=False)
print(S.groupby('cap').size()); g=ev[(ev.neutron_E_eV<ed[0])]; print('cold part cap',g.cap.value_counts(normalize=True).to_dict())
