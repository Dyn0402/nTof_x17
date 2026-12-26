"""figmap.py -- D: when each strip works again (run_145, 15 acquisitions), and the share of working strips against time; table working_share.csv (per channel, ms bin, pulse class)"""
import numpy as np,pandas as pd,glob,matplotlib.pyplot as plt,s1
from wft import io as wio
from rerun.ntof.ringing.char_all import trigtime
pm=wio.strip_position_map(s1.cfgof('run_145','stat090_0000')); E=np.arange(1,33,1.); W={p:np.zeros((31,512)) for p in 'xy'}; N={p:np.zeros(31) for p in 'xy'}
for f in sorted(glob.glob('scan_v2/scan_run_145*.npz')):
    p=f[-5]; z=np.load(f); w=~np.unpackbits(z['blocked'],axis=1).astype(bool)&~z['never']; k=np.digitize(z['ms'],E)-1
    for b in range(31): m=k==b; W[p][b]+=w[m].sum(0); N[p][b]+=m.sum()
S={p:W[p]/N[p][:,None] for p in 'xy'}; t={}
for p,feu in (('x',1),('y',2)):
    o=np.argsort(pm[feu]); o=o[np.isfinite(pm[feu][o])]; q=S[p][:,o]; tt=np.array([E[np.flatnonzero(q[:,j]>.5)[0]]+.5 if (q[:,j]>.5).any() else np.nan for j in range(len(o))]); t[p]=(pm[feu][o],tt)
np.savez('recovery_time.npz',x_pos=t['x'][0],x_ms=t['x'][1],y_pos=t['y'][0],y_ms=t['y'][1])
f,a=plt.subplots(1,3,figsize=(16,4.8))
for p,c in (('x','C0'),('y','C3')): a[0].plot(t[p][0],t[p][1],'.',color=c,label=f'{p} strips')
a[0].set(xlabel='strip position [mm] (strip-map frame)',ylabel='time when the strip works in half of the triggers [ms]'); a[0].legend()
g=np.arange(0,400,4.); med=lambda p:np.array([np.nanmedian(np.r_[np.nan,t[p][1][abs(t[p][0]-u)<4]]) if (abs(t[p][0]-u)<4).any() else np.nan for u in g+2])
M=np.maximum(med('x')[None],med('y')[:,None]); h=a[1].pcolormesh(np.r_[g,400],np.r_[g,400],M,cmap='viridis',vmin=0,vmax=30); f.colorbar(h,ax=a[1],label='both views work from [ms]'); a[1].set(xlabel='x [mm]',ylabel='y [mm]')
T=np.linspace(1,32,100); a[2].plot(T,[np.nanmean(M<=u) for u in T],color='k'); a[2].set(xlabel='time since flash [ms]',ylabel='area of D that works in both views',ylim=(0,1)); f.tight_layout(); f.savefig('fig_recovery_map.png',dpi=100); print([(u,round(float(np.nanmean(M<=u)),2)) for u in (8,12,16,18,20,22,24,26,28)])
