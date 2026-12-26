"""figpose.py -- fig_pose.png from posecheck.csv"""
import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=pd.read_csv('posecheck.csv'); d=R[(R.what=='data')&R.x.notna()]; fig,ax=plt.subplots(1,2,figsize=(9,4.2)); C={'A':'#1f5fa8','C':'#c2571a'}
for a in 'AC':
    q=d[d.arm==a]; t=(q.lo+q.hi)/2; w=(q.hi-q.lo)/2
    for x,v,e in((ax[0],'y','y_err'),(ax[1],'x','x_err')):
        x.errorbar(t,q[v],xerr=w,yerr=q[e],fmt='o',ms=5,color=C[a],label=f'chamber {a}, data'); x.plot(t,q[f'{v}_pred_0.025'],'-',color=C[a],lw=1.3,label=f'{a}, Geant4 at the measured pose'); x.plot(t,q[f'{v}_pred_0.06'],':',color=C[a],lw=1.3,label=f'{a}, more scattering')
ax[0].set_ylabel('height of the crossing point [mm]'); ax[1].set_ylabel('horizontal crossing point x [mm]'); ax[1].set_ylim(-14,-8); ax[0].set_ylim(-37,-26)
for x in ax: x.set_xlabel('time since the flash [ms]'); x.grid(alpha=.25)
ax[0].legend(fontsize=7.5,ncol=1,loc='lower right'); fig.tight_layout(); fig.savefig('fig_pose.png',dpi=140)
