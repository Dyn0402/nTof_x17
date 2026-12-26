"""posecheck.py -- capsule crossing against time with the right sources: 12B decays (Geant4 at the measured pose) after 26 ms, captures (Geant4) before, mixed with the measured 12B share.  Data = background-subtracted height of the focused tracks
(capsule_pose.bg_subtracted) from the late tables of capsule_b12 (>= 12 ms; identical on r4) and data.csv (4-12 ms).  Simulated tracks: own trigger edges, |tan| < 0.5, angle error 25 mrad, + 55 mrad as the variation; same estimator. -> posecheck.csv, fig_pose.png
The 12B share of a window = focused rate at 40-75 ms carried back with 29.5 ms / focused rate of the window (both corrected for the live time). lib = captures of the drawn position, moved to the measured pose by a rigid shift."""
import numpy as np,pandas as pd,sys; from sept26_prelim_analysis import capsule_pose as P,capsule_tof as CT,pass1_tracks as P1
W=[(12,16),(16,20),(20,26),(26,40),(40,75)]; ARM={'A':2,'C':3}; TAU=29.5; EDGE={'A':3.0,'C':2.25}; V=CT.VIEW; rng=np.random.default_rng(3)
def sim(n,a,s):
    d=pd.read_parquet(f'two/cache/sim_{n}.parquet'); d=d[(d.arm==ARM[a])&(d.plas_bar_eV>EDGE[a]*1e6)&(d.wall_bar_eV>.285e6)]; c,nn=V[a]; g={'x':d.gx0.to_numpy(),'y':d.gy0.to_numpy(),'z':d.gz0.to_numpy()}; p={'x':d.px0.to_numpy(),'y':d.py0.to_numpy(),'z':d.pz0.to_numpy()}
    if n=='lib': g={'x':g['x'],'y':g['y'],'z':g['z']}
    t=-g[nn]/p[nn]; k=abs(g[nn]); sx,sy=rng.normal(0,s,(2,len(d))); return pd.DataFrame(dict(pos=g[c],disp=t*p[c]+k*sx,p0_y=g['y'],hgt=g['y']+t*p['y']+k*sy))
def est(T): 
    e=P.estimators(T,per_height=False); return e['x_cross'],e['x_err'],e['y_cross'],e['y_err'],e['f_focus']
R=[]; S={}
for a in 'AC':
    for n in('b12','cap','lib'):
        for s in(.025,.06): T=sim(n,a,s); e=est(T); S[a,n,s]=T; R.append(dict(arm=a,what=f'sim_{n}',smear=s,n=len(T),x=e[0],x_err=e[1],y=e[2],y_err=e[3],f=e[4]))
LV=P1.denominators([12,16,20,26,40,74.]).w_live.to_numpy()
for a in 'AC':
    L=pd.read_parquet(f'/media/dylan/data/x17/sept26_prelim/capsule_b12/late_{a}.parquet'); ref=L[L.ms>=40]; F=[]; 
    for i,(lo,hi) in enumerate(W):
        s=L[(L.ms>=lo)&(L.ms<hi)]; b=P.bg_subtracted(s,ref); e=P.estimators(s,per_height=False); sig=b['purity']*b['n_focus']/LV[i]; F.append(sig); R.append(dict(arm=a,what='data',lo=lo,hi=hi,n=len(s),x=e['x_cross'],x_err=e['x_err'],y=b['y_cross'],y_err=e['y_err']/max(b['purity'],.1),f=e['f_focus'],sig=sig))
    I=lambda lo,hi:np.exp(-lo/TAU)-np.exp(-hi/TAU)
    for i,(lo,hi) in enumerate(W): 
        sh=min(1,F[-1]*I(lo,hi)/I(40,75)/F[i]); r=[q for q in R if q['arm']==a and q['what']=='data'][i]; r['b12_share']=sh
        for s in(.025,.06):
            B=S[a,'b12',s]; C=S[a,'cap',s]; b=est(B); c=est(C); r[f'y_pred_{s}']=sh*b[2]+(1-sh)*c[2]; r[f'x_pred_{s}']=sh*b[0]+(1-sh)*c[0]; r[f'y_pred_err_{s}']=np.hypot(sh*b[3],(1-sh)*c[3])
D=pd.read_csv('/media/dylan/data/x17/holistic2/redo/ana_r4/capsule_pose/data.csv')
for r in D[D.window=='beam_bgsub'].itertuples(): R.append(dict(arm=r.arm,what='data',lo=4,hi=12,n=r.n,y=r.y_cross,x=np.nan))
R=pd.DataFrame(R); R.to_csv('posecheck.csv',index=False); pd.set_option('display.width',250); print(R.round(3).to_string())
