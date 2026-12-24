"""direct.py -- the predicted pair fraction with no formula: among TRIGGERED Geant4 events in the 30k digitised samples, count reconstructed
events with >=1 and >=2 tracks (|tan|<0.5) exactly as events() does; split >=2 by truth; compare with r2*eps2/eps1 on the same events."""
import sys,glob; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17')
import numpy as np,pandas as pd,pyarrow.parquet as pq
from ntof_cosmics.g4_digi.pair_response import reco_tracks
from pathlib import Path
W='/media/ucla/work/ntof_pass2/'; RED='/media/dylan/data/x17/ntof_cosmics/g4_angle/neutrons_ear2_he055e49/'
T=[]
for f in sorted(glob.glob(W+'g4_sim/same_arm/parts/*.parquet')):
    d=pd.read_parquet(f,columns=['file','event','arm','w_min','w_max','trig_arms','px0','py0','pz0','ent','u0','v0','w0']); T.append(d[(d.trig_arms!=0)&d.arm.isin([2,3])])
T=pd.concat(T); T['long']=(T.w_max-T.w_min)>=20
S=pd.read_parquet(W+'g4_sim/same_arm/out/g4_singles.parquet'); S=S[S.trig]
for a,ga in (('A',2),('C',3)):
    t=T[T.arm==ga]; ev=t.groupby(['file','event']).agg(nlong=('long','sum'),nany=('long','size'))
    own=t.groupby(['file','event']).trig_arms.first(); 
    s=S[(S.arm==a)&(S.tu.abs()<.5)&(S.tv.abs()<.5)].groupby(['file','event']).size().rename('nacc'); ev=ev.join(s); ev['nacc']=ev.nacc.fillna(0).astype(int)
    r=[]
    for f in sorted(glob.glob(RED+'r*.parquet')):
        z=pd.read_parquet(f,columns=['eventID','arm','w_lo','w_hi','wall_same_track']); z=z[z.arm==ga]; z=z[(z.w_hi-z.w_lo>20)&(z.wall_same_track==True)]; r.append(pd.DataFrame(dict(file='neutron_bg_job'+Path(f).stem[1:],event=z.eventID)))
    r=pd.concat(r).drop_duplicates().set_index(['file','event']).assign(wall=True); ev=ev.join(r); ev['wall']=ev.wall.fillna(False).astype(bool)
    print(f'== {a}: triggered events with any lepton {len(ev)}; >=1 long {(ev.nlong>0).sum()}; in acceptance 1: {(ev.nacc==1).sum()}, >=2: {(ev.nacc>=2).sum()} -> r2 {(ev.nacc>=2).sum()/(ev.nacc>=1).sum():.4f}')
    print('   share kept by the digi "wall" selection: nacc 0/1/2:',[round(ev[(ev.nlong>0)&(ev.nacc==k)].wall.mean(),3) for k in (0,1)]+[round(ev[ev.nacc>=2].wall.mean(),3)])
    R=pd.read_parquet(W+f'g4_sim/g4_{a}_ear2_he055e49_pass2.parquet',columns=['file','eventID','tracks_json']); R['tr']=R.tracks_json.map(reco_tracks); R['n']=R.tr.map(len)
    Q=R.merge(ev.reset_index(),left_on=['file','eventID'],right_on=['file','event'],how='inner')
    # overlay fakes: >=2 with nlong==1 far apart
    Q['k']=np.minimum(Q.nacc,2); w={k:1/ev[(ev.nacc==k if k<2 else ev.nacc>=2)&((ev.nlong>0)|(k>0))].wall.mean() for k in (0,1,2)}
    Q['w']=Q.k.map(w)
    print('   digitised & triggered',len(Q)); tab=Q.groupby(['k']).agg(N=('n','size'),n1=('n',lambda v:(v>=1).sum()),n2=('n',lambda v:(v>=2).sum())); print(tab.T.to_string())
    n1=Q.n>=1; tr2=(Q.n>=2)&(Q.nlong>=2)
    for lab,wt in (('raw',np.ones(len(Q))),('selection-weighted',Q.w)):
        A=(wt*n1).sum(); B=(wt*tr2).sum(); C=(wt*tr2*(Q.k==2)).sum(); e=np.sqrt((wt**2*tr2).sum())
        print(f'   {lab}: direct prediction, >=2 long leptons: {100*B/A:.2f} +- {100*e/A:.2f} %  (both in entry acceptance: {100*C/A:.2f} %)')
