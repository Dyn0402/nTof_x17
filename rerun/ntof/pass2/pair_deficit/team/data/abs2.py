"""abs2.py -- absolute rates per bunch by time: Geant4 captures (Ph4 flux) against data minus (12B + cosmics), for triggers and for single tracks in A, C; cosmic pair fraction"""
from lib import *; import sys,glob; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17')
import uproot
from sept26_prelim_analysis import capsule_pose as CP
v,e=uproot.open(CP.FLUX4)['h_flux_ear2'].to_numpy()
N=lambda lo,hi:(v*np.log(np.maximum(np.clip(e[1:],lo,hi),1e-12)/np.maximum(np.clip(e[:-1],lo,hi),1e-12))).sum()
w=N(.001,2.)/5e9
T=pd.read_csv('cap.csv'); c=T[(T.arm=='A')&(T.sel=='all')]; C=T[(T.arm=='C')&(T.sel=='all')]; edges=np.r_[c.lo,c.hi.iloc[-1]]
en=np.array([CP.window_energy(t,t)[0] for t in edges]); print('median flight',CP.FLIGHT_M)
S=pd.concat([pq.read_table(f,columns=['event','arm','file','trig_arms','neutron_E_eV','w_min','w_max','cap'],filters=[('trig_arms','>',0)]).to_pandas() for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/g4_sim/same_arm/parts/*.parquet'))])
ev=S.drop_duplicates(['file','event']); lep=S[(S.w_max-S.w_min)>=20]; s5=pd.read_parquet('/media/ucla/work/ntof_pass2/g4_sim/same_arm/out/g4_singles.parquet'); s5=s5[s5.trig&(s5.tu.abs()<.5)&(s5.tv.abs()<.5)]
s5=s5.merge(ev[['file','event','neutron_E_eV']],on=['file','event'])
rows=[]
for i in range(len(c)):
    hi,lo=en[i],en[i+1]; k=lambda d:((d.neutron_E_eV>=lo)&(d.neutron_E_eV<hi)).sum(); dt=edges[i+1]-edges[i]
    r=dict(lo=edges[i],hi=edges[i+1],g4_trig_Hz=k(ev)*w*105560/len(ev)/dt*1e3,dat_cap_Hz=c.cap.iloc[i]*c.R.iloc[i])
    for a,q,eps in(('A',c,.89),('C',C,.85)):
        n=k(s5[s5.arm==a].drop_duplicates(['file','event'])); yb=q.trk_per_trig[(q.lo>=35)&(q.lo<67)].mean(); tr=q.trk_per_trig.iloc[i]*q.R.iloc[i]
        r['g4trk_'+a]=n*w/dt*1e3*eps; r['g4e_'+a]=r['g4trk_'+a]/max(n,1)**.5; r['dat_'+a]=tr; r['datcap_'+a]=tr-yb*(1-q.cap.iloc[i])*q.R.iloc[i]
    rows.append(r)
print(pd.DataFrame(rows).round(1).to_string())
for a in 'AC':
    d=get(['gated','x_t0','y_t0'],a); d=d[d.cosmic&d.gated&(d.x_t0<=300)&(d.y_t0<=300)]; n=d.groupby('ev').size(); print(a,'beam-off tracked events',len(n),'>=2',(n>=2).sum(),100*(n>=2).mean(),'+-',100*(n>=2).sum()**.5/len(n))
