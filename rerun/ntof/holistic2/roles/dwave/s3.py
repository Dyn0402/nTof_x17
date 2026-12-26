"""s3.py -- the late pass-2 wall-confirmed tracks without a live_cm seed: why"""
import numpy as np,pandas as pd,s1,live_cm
from ntof_tracking import wft_beam as wb
from wft import io as wio, seed as ws
S0,S=np.load('/tmp/dw_S.npy',allow_pickle=True); tag='260805_14H06_000'; cfg=s1.cfgof('run_145','stat090_0000'); pm=wio.strip_position_map(cfg)
t=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic/tracks/cache/trk_D.parquet',filters=[('tag','==',tag),('gated','==',True),('ms','>',30),('wall_D','==',True)])
live_cm.install_beam(wb,cfg); H=wb.read_hits_tag(f'x_datrun_{tag}_feu-combined_hits.root',(1,2)); print('rel floor',ws.SIG_REL_FLOOR)
C=pd.read_parquet(f'/media/ucla/work/ntof_pass2/stage2/run_145/stat090_0000/D/run_145_stat090_0000_{tag}_D.candidates.parquet')
for e in [1667, 3242, 4538, 4643, 4903, 5162, 6696, 7417, 7619]:
    q=t[t.ev==e].iloc[0]; print(e,'x_local %.0f y_local %.0f dca %.0f qx %.0f qy %.0f'%(q.x_local,q.y_local,q.dca_source_mm,q.x_q_sum,q.y_q_sum),'d_hole',q.d_hole)
    for p,f in (('x',1),('y',2)):
        h=H[(H.eventId==e)&(H.feu==f)]; pos=pm[f][h.channel]; o=np.argsort(pos); c=C[(C.event_id==e)&(C.plane==p)].sort_values('rank').iloc[0]
        print('  ',p,'seeds',len(S.get(e,{}).get(p,[])),'pass2 p0 %.0f tan %.2f'%(c.p0,c.tan_theta),'hits (pos,sig)',[(round(float(pos[i]),1),round(float(h.significance.iloc[i]),0)) for i in o][:14])
