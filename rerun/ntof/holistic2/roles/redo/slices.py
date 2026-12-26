"""slices.py ARM -- same-chamber pairs per slice of the time since the flash, real pairs against pairs mixed from different triggers of the SAME slice and sub-run (det_a_intra.pairs on the tracks that sc12.py saved), with and without the points. -> slices_<ARM>.csv, slices_<ARM>.parquet"""
import os,sys,glob,re; arm=sys.argv[1]
os.environ.update(DET_INTRA_ARM=arm,DET_INTRA_TAN_MAX='0.5',DET_INTRA_AXIS='measured',DET_INTRA_T0_MAX='300.0',DET_INTRA_WALL='1',DET_INTRA_TOF_MIN_MS='nan')
import numpy as np,pandas as pd; from sept26_prelim_analysis import det_a_intra as I
A=os.environ['X17_PASS1_ANA']; V='/media/ucla/work/ntof_pass2/stage3_r4/'; W=[(1,8),(8,12),(12,25),(25,76)]; PP=[]; N={}
for f in sorted(glob.glob(f'{A}/trk/{arm}_run_*.parquet')):
    t=pd.read_parquet(f); run=t.run.iloc[0]; L=[]
    for s in t.subrun.unique():
        v=pd.read_parquet(f'{V}tracks_{run}_{s}.parquet',columns=['event_id','x_local','t_since_flash_ns','point_like','corner_fake','trig_this_arm'],filters=[('arm','=',arm)]); L.append(v.assign(subrun=s))
    v=pd.concat(L).drop_duplicates(['subrun','event_id','x_local']); n=len(t); t=t.merge(v,on=['subrun','event_id','x_local'],how='left'); assert len(t)==n; t['ms']=t.t_since_flash_ns/1e6; t['pt']=t.point_like.astype('boolean').fillna(False).astype(bool)|t.corner_fake.astype('boolean').fillna(False).astype(bool)
    for nm,q in (('all',t),('no points',t[~t.pt])):
        for lo,hi in W:
            z=q[(q.ms>=lo)&(q.ms<hi)].reset_index(drop=True)
            if len(z)<2: continue
            c=z.groupby('key').size(); k=(nm,lo,hi); N.setdefault(k,[0,0]); N[k][0]+=len(c); N[k][1]+=int((c>=2).sum()); P=I.pairs(z,run)
            if len(P): PP.append(P.assign(sel=nm,lo=lo,hi=hi,run=run))
P=pd.concat(PP,ignore_index=True); P.to_parquet(f'{A}/slices_{arm}.parquet',index=False); R=[]
for (nm,lo,hi),(n1,n2) in N.items():
    p=P[(P.sel==nm)&(P.lo==lo)]
    for s,m in (('all pairs',np.ones(len(p),bool)),('wall on a leg',p.wall.to_numpy(bool)),('own coincidence',p.tag_A.to_numpy(bool)),('wall on both legs',p.wall2.to_numpy(bool))):
        q=p[m]; r,x=q[~q.mixed.astype(bool)],q[q.mixed.astype(bool)]; kr,kx=int(r.vertex.sum()),int(x.vertex.sum()); e=kx/max(len(x),1)*len(r); ee=e/np.sqrt(max(kx,1)); R.append(dict(arm=arm,sel=nm,lo=lo,hi=hi,cut=s,events=n1,events2=n2,frac_pct=100*n2/n1,pairs=len(r),mixed=len(x),vertex=kr,expected=e,e_exp=ee,sigma=(kr-e)/np.sqrt(max(e,1)+ee**2),ratio=kr/e if e else np.nan))
R=pd.DataFrame(R); R.to_csv(f'slices_{arm}.csv' if 0 else os.environ['R']+f'/slices_{arm}.csv',index=False); print(R.round(3).to_string())
