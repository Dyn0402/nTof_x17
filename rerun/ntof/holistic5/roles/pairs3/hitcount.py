"""hitcount.py -- number of hits per view in run_145 stat090_0000 tag 000 for late (> 26 ms) triggers that belong to ANOTHER arm and hold no track of the arm studied: how noisy is an ordinary empty trigger of D (and A, C)? -> choice of the overlay cut"""
from dgD import *; from ntof_tracking import wft_beam as WB
f=pd.read_parquet(P+f'/holistic/match/flags3/{RUN}_{SUB}.parquet'); print(f.columns.tolist()[:30]); f=f.set_index('eventId')
t=pd.read_parquet(P+'/stage3_r5/tracks_run_145_stat090_0000.parquet',columns=['event_id','tag','arm','gated']); t=t[t.tag.astype(str)==TAG]; late=f.index[f.t_ns/1e6>=26]
for a in 'DAC':
    cfg=WB.beam_config(a,RUN,SUB); fx,fy=cfg.MX17_FEU_X,cfg.MX17_FEU_Y; H=WB.read_hits_tag(WB.hits_file_for_tag(cfg,TAG),(fx,fy)); L_=late[(late>=H.eventId.min())&(late<=H.eventId.max())]; n=H.groupby(["eventId","feu"]).size().unstack(fill_value=0).reindex(L_,fill_value=0); w=t[t.arm==a].event_id.unique(); e=n[~n.index.isin(w)]; m=e.max(axis=1); print(a,'late triggers',len(n),'without any track row',len(e),'| largest view hits: quantiles',np.percentile(m,[10,25,50,75,90]),'share <=4: %.2f <=8: %.2f <=12: %.2f <=20: %.2f'%tuple((m<=k).mean() for k in (4,8,12,20)))
