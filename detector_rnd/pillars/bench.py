import glob, sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shadow import *
from concurrent.futures import ProcessPoolExecutor
B='/media/ucla/work/pillars/eos/cosmic_bench/Analysis_pass1/'
PUB={'mx17_3':'A','mx17_2':'B','mx17_6':'C','mx17_7':'D','mx17_4':'E'}
DP2={'mx17_2':.025**2/.0393,'mx17_3':.023**2/.0358,'mx17_4':.020**2/.0330,'mx17_6':.018**2/.0242,'mx17_7':.0225**2/.0368}  # mm2 per mm of drift (bundles)
def load(det):
    D=[]
    for f in sorted(glob.glob(B+f'*/*/{det}/wft/bow_gate_table.parquet')):
        if 'det3_det4_overnight_6-23' in f and det=='mx17_3': continue
        d=pd.read_parquet(f); g=d.x_ok&d.y_ok&d.x_quality_ok&d.y_quality_ok&(d.n_tracks==1)&~d.spark&(d.x_q_sum>0)&(d.y_q_sum>0)
        d=d[g&(d.x_tan_theta.abs()<.6)&(d.y_tan_theta.abs()<.6)]
        if len(d)<30: continue
        D.append(pd.DataFrame(dict(x=d.x_p0,y=d.y_p0,tx=d.x_tan_theta,ty=d.y_tan_theta,rx=d.tan_ref_x,ry=d.tan_ref_y,qx=d.x_q_sum,qy=d.y_q_sum,sat=(d.x_n_sat_strips>0)|(d.y_n_sat_strips>0),c2x=d.x_chi2/d.x_dof.clip(1),c2y=d.y_chi2/d.y_dof.clip(1),run=f[len(B):].rsplit('/wft',1)[0])))
    d=pd.concat(D,ignore_index=True); xhi=398; ylo,yhi=18,380
    d=d[(d.x>15)&(d.x<383)&(d.y>ylo+8)&(d.y<yhi-8)]
    if det=='mx17_7': d=d[d.x>202]
    lq=np.log(.5*(d.qx+d.qy))-.5*np.log(1+d.tx**2+d.ty**2); grp=pd.factorize(d.run)[0]
    d['r']=smooth_resid(d.x.values,d.y.values,lq.values,grp,cell=25.)
    return d.reset_index(drop=True)
def one(a):
    det,R,sp=a; d=load(det); sh=Shadow(R,DP2[det],28.5,sp)
    A,E=corners(sh,*[d[k].values for k in ('x','y','tx','ty','r')]); o=np.delete(A.ravel(),0); T=sh(d.x.values,d.y.values,d.tx.values,d.ty.values)
    s=f"{PUB[det]} R {R} s_pos {sp} n {len(d):6d} rms(r) {d.r.std():.3f} <T> {T.mean():.4f} rms T {T.std():.4f} max {T.max():.2f} | slope at pillar {A[0,0]:+.3f} +- {E[0,0]:.3f}; 35 others mean {o.mean():+.3f} rms {o.std(ddof=1):.3f}"
    g,P,Q=phase_scan(sh,*[d[k].values for k in ('x','y','tx','ty','r')],n=18); Z=P/Q; k=np.unravel_index(Z.argmax(),Z.shape)
    s+=f" | free phase: max Z {Z.max():.1f} a {P[k]:.2f} at (+{g[k[0]]:.2f},+{g[k[1]]:.2f}); min Z {Z.min():.1f}"
    return s
if __name__=='__main__':
    with ProcessPoolExecutor(10) as ex:
        for s in ex.map(one,[(d,R,sp) for d in ('mx17_3','mx17_2','mx17_6','mx17_7','mx17_4') for R,sp in ((.3,.35),(.45,.35))]): print(s,flush=True)
