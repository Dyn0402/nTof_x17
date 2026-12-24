"""Data, gated tracks >=25 ms: who triggered, plastic/wall amplitude of events with a track in the arm. scint_stack tables."""
import pandas as pd,numpy as np,glob
cols=['run','subrun','event_id','arm','n_trk','t_since_flash_ns','hw_A','hw_B','hw_C','hw_D','x_t0','y_t0','p1_amp_on','p2_amp_on']+[f'w{i}_amp_on' for i in range(1,9)]
D=[]
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/ana/scint_stack/tracks/stack_run_*.parquet')):
    t=pd.read_parquet(f,columns=cols); t=t[(t.t_since_flash_ns>=25e6)&(t.x_t0<=300)&(t.y_t0<=300)]
    t['wall']=np.stack([t[f'w{2*g+1}_amp_on'].fillna(0)+t[f'w{2*g+2}_amp_on'].fillna(0) for g in range(4)],1).max(1); t['pl']=t[['p1_amp_on','p2_amp_on']].max(axis=1).fillna(0)
    t['run']=t.run.astype(str);t['subrun']=t.subrun.astype(str);t['arm']=t.arm.astype(str)
    D.append(t.drop(columns=[c for c in cols if c[0]=='w']))
D=pd.concat(D,ignore_index=True); D.to_parquet('data_late_tracks.parquet')
E=D.groupby(['run','subrun','event_id','arm']).agg(n=('arm','size'),wall=('wall','first'),pl=('pl','first'),**{f'hw_{a}':(f'hw_{a}','first') for a in 'ABCD'}).reset_index(); E.to_parquet('data_late_events.parquet')
for a in 'ACD':
    e=E[E.arm==a]; own=e[f'hw_{a}']; oth=e[[f'hw_{b}' for b in 'ABCD' if b!=a]].any(axis=1)
    for l,m in (('all',own|True),('own',own),('own only',own&~oth),('other only',oth&~own),('none',~own&~oth)):
        k=(e[m].n>=2).sum();N=m.sum(); print(a,l,N,f'share={m.mean():.4f} n>=2 {k/max(N,1)*100:.3f}+-{np.sqrt(k)/max(N,1)*100:.3f}%')
