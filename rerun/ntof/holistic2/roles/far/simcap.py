"""simcap.py -- capsule 12B at the MEASURED pose (1e7 decays, g4lib2/parts_pose_b12_moved, truth): triggered arms with one track, direction at the gap; -> cache/simcap.parquet (one row per track, arm A..D) ; also prints true (unsmeared) miss tails.  argv: b12_moved|cap_moved|cap_drawn"""
import sys,glob,numpy as np,pandas as pd
from base import miss
WE=np.array([.33,.29,.33,.32]); PE=np.array([[3.17,2.93],[1.75,2.41],[2.10,2.41],[2.81,2.20]]).mean(1) # MeV, A B C D (scint F2/F3, mean of the bars)
C=['event','arm','file','track','w_min','w_max','gx0','gy0','gz0','px0','py0','pz0','ke0','wall_bar_eV','plas_bar_eV']
S={0:3,1:1,2:0,3:2}
if __name__=='__main__':
    t=sys.argv[1]; F=sorted(glob.glob(f'../../g4lib2/parts_pose_{t}/*.parquet')); O=[]; g=np.random.default_rng(5)
    for f in F:
        d=pd.read_parquet(f,columns=C); d['a']=d.arm.map(S); w=d.wall_bar_eV/1e6; p=d.plas_bar_eV/1e6; w=w+g.normal(size=len(d))*.11*np.sqrt(w*.47); p=p+g.normal(size=len(d))*.12*np.sqrt(p*3.455); d['W'],d['P']=w,p; d=d[(d.w_max-d.w_min>=20)&(w>WE[d.a])&(p>PE[d.a])]; O.append(d)
    d=pd.concat(O,ignore_index=True); d=d.rename(columns=dict(gx0='p0_x',gy0='p0_y',gz0='p0_z',px0='d_x',py0='d_y',pz0='d_z')); d['nt']=d.groupby(['file','event','arm']).track.transform('size'); d=d.sort_values('ke0',ascending=False).drop_duplicates(['file','event','arm']); print(len(F),'files, triggered arms with a track',d.a.value_counts().to_dict())
    R=[]
    for i,a in enumerate('ABCD'):
        q=d[d.a==i].copy(); z=('d_z','d_x') if a in 'AC' else ('d_x','d_z'); q['tx']=q[z[1]]/q[z[0]]; q['ty']=q.d_y/q[z[0]].abs(); q=miss(q,'A' if a in 'AC' else 'D'); R.append(q)
        k=(q.tx.abs()<.5)&(q.ty.abs()<.5); print(a,k.sum(),'TRUE: |s|>40/60/100 %.4f %.4f %.4f'%tuple((q.s[k].abs()>x).mean() for x in (40,60,100)),'s68 %.1f'%((q.s[k].quantile(.84)-q.s[k].quantile(.16))/2),'median ya %.0f'%q.ya[k].median())
    pd.concat(R)[['a','event','file','nt','p0_x','p0_y','p0_z','d_x','d_y','d_z','ke0','W','P','tx','ty','s','ya','yc','doca']].to_parquet(f'cache/sim_{t}.parquet')
