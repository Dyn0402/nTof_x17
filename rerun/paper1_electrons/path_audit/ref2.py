import numpy as np,pandas as pd
W='/media/ucla/work/ntof_pass2/'; H=W+'holistic8/refpoint/'
def r68(x): x=np.asarray(x); x=x[np.isfinite(x)]; x=x[abs(x)<100]; return (np.quantile(x,.84)-np.quantile(x,.16))/2
g=np.array([-9.2,-12.6,-13.2,-11.3,-7.7,-3.5,.5,4.2,7.1,9.3,10.3,10.3,9.1,6.9])/1e3   # d(slope)/dx, bins from the mesh, positive slope = away from mesh
j=pd.read_parquet(H+'ej.parquet').reset_index(drop=True); k=['file','eventID','trackID','armID']; gas=pd.read_parquet(H+'gas.parquet'); gas['kl']=(gas.wlo*1000).round(); gas['kh']=(gas.whi*1000).round()
j=j.merge(gas.drop_duplicates(['kl','kh','su'])[['kl','kh','su']+k],on=['kl','kh','su'],suffixes=('','_g')); j=j.rename(columns={c+'_g':'K'+c for c in k if c+'_g' in j}); kc=['K'+c if 'K'+c in j else c for c in k]
s=pd.read_parquet(W+'g4lib2/b12_digi/steps.parquet').sort_values(k+['time'],kind='stable'); print([c for c in s.columns])
key=set(map(tuple,j[kc].astype(str).to_numpy())); s['kk']=list(map(tuple,s[k].astype(str).to_numpy())); D={n:(d.w.to_numpy(),d.u.to_numpy(),d.edep.to_numpy()) for n,d in s[s.kk.isin(key)].groupby('kk')}
sd=np.full(len(j),np.nan); sq=sd.copy(); ns=sd.copy(); qq=sd.copy()
for i,(n,iu,fu) in enumerate(zip(map(tuple,j[kc].astype(str).to_numpy()),j.iu,j.fu)):
    w,u,e=D[n]; m=np.r_[True,np.diff(w)>0]; ns[i]=len(w); qq[i]=e.sum(); w,u=w[m],u[m]
    if len(w)<4: continue
    lo,hi=j.wlo[i] if 'wlo' in j else w.min(),w.max(); c=hi-(np.arange(14)+.5)*(hi-lo)/14; x=np.interp(c,w,u-(iu+fu*w)); sd[i]=fu-(g@x)*30.2/(hi-lo)
j['sd']=sd; j['ns']=ns; j['qq']=qq; print('steps per track',np.nanmedian(ns),'det-chord s68 mrad',r68(1e3*(j.sd-j.fu)),'corr with (reco - chord)',np.corrcoef(np.clip(np.nan_to_num(1e3*(j.sd-j.fu)),-20,20),np.clip(j.ch,-40,40))[0,1])
rng=np.random.default_rng(0); sq=lambda v:np.sign(v)*abs(v)**.5; j=j[np.isfinite(j.sd)]
for A in 'AC':
    m=pd.read_parquet(W+f'g4_sim/muons_{A}_pass2.parquet'); m=m[m.x_ok&m.x_quality_ok&(m.tan_u.abs()<.5)&(m.tan_v.abs()<.5)]; sg=np.sign(np.corrcoef(m.x_tan_theta,m.tan_u)[0,1]); m['r']=1e3*(sg*m.x_tan_theta-m.tan_u); m=m[m.r.abs()<100]
    if A=='A': print([c for c in m.columns if 'q' in c or 'ke' in c or 'edep' in c])
    q=j[j.arm_==A]; h,_=np.histogram(q.tan_u.abs(),np.linspace(0,.5,6)); mh,_=np.histogram(m.tan_u.abs(),np.linspace(0,.5,6)); p=(h/np.maximum(mh,1))[np.minimum((m.tan_u.abs()*10).astype(int),4)]; p=p/p.sum(); R=lambda n:rng.choice(m.r.to_numpy(),n,p=p)
    M=r68(R(200000)); En,Ga,Ch=r68(q.en),r68(q.ga),r68(q.ch); print(A,len(q),f'muon {M:.1f} chord {Ch:.1f} gas {Ga:.1f} entry {En:.1f}; their excess {sq(En**2-M**2-Ga**2):.1f}; excess against chord {sq(Ch**2-M**2):.1f}; charge x_q_sum e {q.x_q_sum.median():.0f} mu {m.x_q_sum.median():.0f}')
    for n,x in (('conv, chord',q.ga),('conv, fit weights',1e3*(q.sd-q.su))):
        x=x.to_numpy(); e=np.mean([r68(np.repeat(x,20)+R(20*len(x))) for _ in range(5)]); b=np.std([r68(rng.choice(q.en,len(q)))**2 for _ in range(200)]); print(f'   {n}: expected {e:.1f} seen {En:.1f} excess {sq(En**2-e**2):.1f} mrad (var {En**2-e**2:.0f}+-{b:.0f})')
    dw=1e3*(sg*q.x_tan_theta-q.sd); print(f'   reco - fit-weighted path {r68(dw):.1f}')
    for lo,hi in ((4,6),(6,8),(8,13)):
        a=q[(q.ke>=lo)&(q.ke<hi)]; print(f'   {lo}-{hi} MeV n {len(a)}: against chord {r68(a.ch):.1f}, excess over muon {sq(r68(a.ch)**2-M**2):.1f}; gas {r68(a.ga):.1f}')
    print('   by structure',{n:(len(a),round(r68(a.ch),1)) for n,a in q.groupby('str_')})
