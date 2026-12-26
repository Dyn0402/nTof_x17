"""simred.py -- Geant4 at the measured capsule pose: 12B decays (parts_pose_b12_moved, 1e7 decays, beam offset (6,0)) and captures (parts_pose_cap_moved, 38 x 5e6 neutrons). One row per event and arm: the electron track with the largest energy that
crosses >= 20 mm of the drift gap with |tan| < 0.5 in both views, and the wall and plastic deposits. lib = captures of the large library at the drawn capsule position (5e9 neutrons). Events with a second arm or a trigger candidate are kept. -> cache/sim_{b12,cap}.parquet, with N.sim"""
import glob,json,numpy as np,pandas as pd,sys
from sept26_prelim_analysis.same_chamber_g4 import frame
D='/media/ucla/work/ntof_pass2/g4lib2/'; C=['event','arm','track','w_min','w_max','particle','op','ox','oy','oz','gx0','gy0','gz0','u0','v0','w0','px0','py0','pz0','ke0','wall_bar_eV','plas_bar_eV']
for nm,pat in [x for x in (('b12','parts_pose_b12_moved'),('cap','parts_pose_cap_moved'),('lib','parts_lib')) if x[0] in (sys.argv[1:] or ['b12','cap','lib'])]:
    F=sorted(glob.glob(D+pat+'/*.parquet')); O=[]; N=0; X=pd.read_parquet(F[0]); fr={a:frame(X,a)[0] for a in range(4)}; w='weight' in X
    if nm=='b12': q=X[X.op=='Radioactivation']; print('decay points of tracks: x %.1f z %.1f mean, radius about (-12.2,-5.7) median %.1f'%(q.ox.mean(),q.oz.mean(),np.hypot(q.ox+12.2+.082*(q.oy+35)*0,q.oz+5.7).median()))
    print({a:(round(X[X.arm==a].gx0.mean()),round(X[X.arm==a].gz0.mean())) for a in range(4)})
    for i,f in enumerate(F):
        N+=json.load(open(f[:-8]+'.json'))['C']['N.sim']; d=pd.read_parquet(f,columns=C+(['weight'] if w else [])); d=d[(d.w_max-d.w_min>=20)&d.particle.isin(['e-','e+'])]; o=[]
        for a in range(4):
            q=d[d.arm==a]; v=np.c_[q.px0,q.py0,q.pz0]@fr[a].T; o.append(q[(abs(v[:,0]/v[:,2])<.5)&(abs(v[:,1]/v[:,2])<.5)])
        d=pd.concat(o).sort_values('ke0',ascending=False).drop_duplicates(['event','arm']); g=d.groupby('event'); k=(g.arm.transform('size')>=2)|((d.wall_bar_eV>2e5)&(d.plas_bar_eV>1.4e6)); d=d[k].drop(columns=['particle','w_min','w_max','u0','v0','w0','track']); d['file']=i; O.append(d)
    d=pd.concat(O,ignore_index=True); d.attrs={}; d.to_parquet(f'cache/sim_{nm}.parquet'); json.dump(dict(N=N),open(f'cache/sim_{nm}.json','w')); print(nm,len(F),'N',N,'rows',len(d),flush=True)
