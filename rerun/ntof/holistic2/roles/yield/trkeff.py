"""trkeff.py -- efficiency of the counters behind a pointing track: single gated tracks >= 25 ms in A, C, D that point well inside a bar; how often does the pointed bar / wall group give no signal.
Two samples: events triggered by ANOTHER arm (unbiased for this arm) and all. -> trkeff.csv"""
import pandas as pd,numpy as np,glob,json
D=json.load(open('/media/ucla/work/ntof_pass2/ana/scint_stack/ana/meta.json'))['cal']; G=pd.read_csv('/media/ucla/work/ntof_pass2/ana/scint_stack/geometry.csv').drop_duplicates('arm').set_index('arm'); cap=dict(A=-9.3,C=9.3,D=3.45); O=[]
cols=['run','arm','n_trk','t_since_flash_ns','u_mm','v_mm','tan_raw_x','tan_v_raw','hw_A','hw_B','hw_C','hw_D','p1_amp_on','p2_amp_on','gated']+[f'w{i}_amp_on' for i in range(1,9)]
F=sorted(glob.glob('/media/ucla/work/ntof_pass2/ana/scint_stack/tracks/*.parquet')); import pyarrow.parquet as pq; have=pq.read_schema(F[0]).names; cols=[c for c in cols if c in have]; X=[]
for f in F: t=pd.read_parquet(f,columns=cols); t=t[(t.n_trk==1)&(t.t_since_flash_ns>=25e6)&(t.arm!='B')]; t['arm']=t.arm.astype(str); X.append(t)
t=pd.concat(X,ignore_index=True); t=t[t.gated] if 'gated' in t else t
for a in 'ACD':
    d=t[t.arm==a]; c=D[a]; g=G.loc[a]; ax=(d.u_mm-cap[a])/g.w_strip; uw=d.u_mm+g.L_wall*(c['alpha']*ax+c['lam']*d.tan_raw_x)-c['off_w']; up=d.u_mm+g.L_plas*(c['alpha']*ax+c['lam']*d.tan_raw_x)-c['off_p']; vp=d.v_mm+g.L_plas*c['lam_v']*d.tan_v_raw
    oth=np.logical_or.reduce([d['hw_'+x] for x in 'ABCD' if x!=a and 'hw_'+x in d]); own=d['hw_'+a]; w=d[[f'w{i}_amp_on' for i in range(1,9)]].max(axis=1)>0; p=d[['p1_amp_on','p2_amp_on']].max(axis=1)>0
    ins=(up.abs()>45)&(up.abs()<150)&(vp.abs()<90)&(uw.abs()<180)
    for nm,k in(('other arm triggered, not required own',oth&ins),('same, wall fired',oth&ins&w)):
        n=k.sum(); m1=(~p[k]).mean() if n else np.nan; mw=(~w[k]).mean() if n else np.nan; O.append(dict(arm=a,sample=nm,n=int(n),plastic_missing=m1,err=np.sqrt(m1*(1-m1)/max(n,1)),wall_missing=mw))
O=pd.DataFrame(O); O.to_csv('trkeff.csv',index=False); print(cols); print(O.round(4).to_string())
