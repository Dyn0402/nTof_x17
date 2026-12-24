"""abs_newlib.py -- capture triggers and tracks per bunch, data against the old library (he055e49) and the test of the new one (measured Al cascade + mechanics).  Run with team/data/lib.py and results/cap.csv in the working directory."""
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

R=pd.DataFrame(rows); R.to_csv('abs_old.csv',index=False)
from pathlib import Path
from sept26_prelim_analysis import same_chamber_g4 as G
import json
def tot(p):
    L,C=G.load(Path(p)); n={}
    for arm,a in ((2,'A'),(3,'C')):
        Ro,t,_=G.frame(L,arm); T=L[(L.arm==arm)&((L.w_max-L.w_min)>=20)&(L.trig_arms>0)&(L.cap=='ncapture_wall_al')]; d=np.c_[T.px0,T.py0,T.pz0]@Ro.T
        n[a]=T[(abs(d[:,0]/d[:,2])<.5)&(abs(d[:,1]/d[:,2])<.5)].drop_duplicates(['file','event']).shape[0]/C['N.sim']*1e7
    return C['trig.events']/C['N.sim']*1e7,n,C['N.sim']
o=tot('/media/ucla/work/ntof_pass2/g4_sim/same_arm/parts'); n=tot('/media/ucla/work/ntof_pass2/g4lib2/parts_n'); print('per 1e7: old',o,'new',n)
f={'trig':n[0]/o[0],'A':n[1]['A']/o[1]['A'],'C':n[1]['C']/o[1]['C']}; print('new/old',f)
q=R[(R.lo>=12)&(R.hi<=25)]; w=q.hi-q.lo; s=lambda c:(q[c]*w).sum()
print('12-25 ms, triggers data/old %.2f  data/new %.2f'%(s('dat_cap_Hz')/s('g4_trig_Hz'),s('dat_cap_Hz')/s('g4_trig_Hz')/f['trig']))
for a in 'AC':
    x=s('datcap_'+a)/s('g4trk_'+a); print(a,'tracked capture events data/old %.2f  data/new %.2f'%(x,x/f[a]),'  subtraction +-5 %% of 12B tracks moves data by %.0f %%'%(5*(s('dat_'+a)-s('datcap_'+a))/s('datcap_'+a)))
    print(q[['lo','hi','dat_'+a,'datcap_'+a,'g4trk_'+a]].round(1).to_string(index=False))
