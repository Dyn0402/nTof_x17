"""wrong.py -- live_cm fits that lie on nothing.  Per view of each final track (gated, wall, <40 mm, amp>.25): channels above 3.5/5 sigma inside the fitted column, and the strongest cluster outside it.
Uses the corrected waveforms' peaks (scan_v2, 22 acquisitions of the 37)."""
import numpy as np,pandas as pd,os,s1
from wft import io as wio
pm=wio.strip_position_map(s1.cfgof('run_145','stat090_0000')); T=pd.read_parquet('ev_tracks.parquet').reset_index(drop=True); T=T[(T.ampn>=.25)|(T['mode']=='pass2')]; out=[]
for (run,sub,tag),d in T.groupby(['run','subrun','tag']):
    if not os.path.exists(f'scan_v2/scan_{run}_{sub}_{tag}_x.npz'): continue
    d=d.copy()
    for p,feu in (('x',1),('y',2)):
        z=np.load(f'scan_v2/scan_{run}_{sub}_{tag}_{p}.npz'); ix={int(e):i for i,e in enumerate(z['ev'])}; pk,mn=z['pk'],z['mn']; pos=pm[feu]; o=np.argsort(pos); o=o[np.isfinite(pos[o])]; R=[]
        for e,p0,t in zip(d.event_id,d[p+'_p0'],d[p+'_tan_theta']):
            i=ix[int(e)]; Z=np.where(mn[i]>-5,pk[i],0).astype(float)[o]; x=pos[o]; w=np.abs(x-(p0+14*t))<=14*abs(t)+2; w2=np.abs(x-(p0+14*t))<=14*abs(t)+6
            a=np.flatnonzero((Z>5)&~w2); best=0.;bn=0;bx=np.nan
            if len(a):
                for g in np.split(a,np.flatnonzero(np.diff(a)>2)+1):
                    if len(g)>=3 and Z[g].sum()>best: best=Z[g].sum();bn=len(g);bx=x[g].mean()
            R.append(((Z[w]>3.5).sum(),(Z[w]>5).sum(),Z[w][Z[w]>3.5].sum(),best,bn,bx,Z[w].max() if w.any() else 0))
        d[[p+c for c in ('n3','n5','sin','sout','nout','xout','mx')]]=np.array(R,float)
    out.append(d)
d=pd.concat(out); d['cut']=((np.log(d.x_q_sum/d.y_q_sum)+.07).abs()<1.2)&(d[['x_n_strips','y_n_strips']].max(axis=1)<=60)
for p in 'xy': d[p+'none']=~((d[p+'n3']>=2)&(d[p+'n5']>=1)); d[p+'else']=d[p+'sout']>2*d[p+'sin']
d['none']=d.xnone|d.ynone; d['pt']=d.wall&(d.dca<40); d['b']=pd.cut(d.ms,[12,18,20,22,24,26,30,76]); d['b']=d.b.astype(str); d.to_parquet('wrong.parquet')
if __name__=='__main__':
    for n,q in (('pass2 pointing (amp)',d[(d['mode']=='pass2')&d.pt&(d.ampn>=.25)]),('live pointing',d[(d['mode']=='live')&d.pt]),('live pointing + cut',d[(d['mode']=='live')&d.pt&d.cut]),('live NOT pointing + cut',d[(d['mode']=='live')&~d.pt&d.cut])):
        print(n); print(q.groupby('b',observed=True).agg(n=('ms','size'),x_nothing=('xnone','mean'),y_nothing=('ynone','mean'),either=('none','mean'),x_better_elsewhere=('xelse','mean'),y_better_elsewhere=('yelse','mean')).round(3).to_string())
