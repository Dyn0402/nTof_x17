"""As ge2.py for events WITH a gated track that points at the capsule (A, C; stack tables, >= 40 ms) and simulation with a track in the gap. Bulk data; per-event rows."""
import warnings; warnings.filterwarnings('ignore')
import pandas as pd,numpy as np,glob
Rr=pd.read_csv('escale_40_74.csv'); r=Rr[Rr.ch.str[0]=='P']; r=r[((r.ch.str[2]=='1')&(r.sim=='L'))|((r.ch.str[2]=='2')&(r.sim=='R'))].set_index('ch'); w=Rr[Rr.ch.str[0]=='W'].set_index('ch'); rng=np.random.default_rng(1)
cols=['run','subrun','event_id','arm','n_trk','t_since_flash_ns','dca_axis_mm','p1_amp_on','p2_amp_on','u_mm','tan_raw_x','l_amp_on']+[f'w{i}_amp_on' for i in range(1,9)]; X=[]
for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/ana/scint_stack/tracks/*.parquet')):
    t=pd.read_parquet(f,columns=cols); t=t[(t.t_since_flash_ns>=40e6)&t.arm.isin(['A','C'])]; t['arm']=t.arm.astype(str); t['d']=t.dca_axis_mm.abs(); X.append(t.sort_values('d').drop_duplicates(['subrun','event_id','arm']))
X=pd.concat(X); S=pd.concat([pd.read_parquet(f) for f in glob.glob('../calo/sim/b12m*.parquet')]); S['A']=S.arm.map({0:'D',1:'B',2:'A',3:'C'}); out=[]
from ge2 import props
for a in 'AC':
    kw=np.array([w.k_12B[f'W{a}{g}'] for g in(1,2,3,4)]); kp=np.array([r.k_12B[f'P{a}{b}'] for b in(1,2)]); d=X[X.arm==a]; W=np.stack([d[f'w{2*g+1}_amp_on'].fillna(0)+d[f'w{2*g+2}_amp_on'].fillna(0) for g in range(4)],1)/kw; P=d[['p1_amp_on','p2_amp_on']].fillna(0).to_numpy()/kp
    s=S[(S.A==a)]; G=s[['g0','g1','g2','g3']].to_numpy(); G=np.maximum(G+rng.normal(size=G.shape)*.10*np.sqrt(G*.462),0); Q=s[['pL','pR']].to_numpy(); Q=np.maximum(Q+rng.normal(size=Q.shape)*.15*np.sqrt(Q*3.4),0); c=lambda W,P:(W.max(1)>.38)&(P.max(1)>3.3)
    for lab,kd,ks in(('track, |dca|<30',(d.d<30).to_numpy(),(s.ntrk>=1).to_numpy()),('1 track, |dca|<30',((d.d<30)&(d.n_trk==1)).to_numpy(),(s.ntrk==1).to_numpy()),('track, |dca|>60',(d.d>60).to_numpy(),(s.ntrk>=1).to_numpy()),('sim no track',(d.d<30).to_numpy(),(s.ntrk==0).to_numpy())):
        kd=kd&c(W,P); ks=ks&c(G,Q); fd,fs=props(W[kd],P[kd]),props(G[ks],Q[ks]); o=dict(arm=a,sel=lab,n=kd.sum(),nsim=ks.sum())
        for q in('ge2','ge2_nonadj','wall16','wall24','bothbars','p6'): o[q]=f'{100*fd[q].mean():.2f}+-{100*np.sqrt(fd[q].sum())/kd.sum():.2f} / {100*fs[q].mean():.2f}+-{100*np.sqrt(fs[q].sum())/ks.sum():.2f}'
        out.append(o)
T=pd.DataFrame(out); T.to_csv('ge2trk.csv',index=False); print(T.to_string())
