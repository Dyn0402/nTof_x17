import pandas as pd, numpy as np
P='/media/ucla/work/ntof_pass2/'
for a in 'AC':
    d=pd.read_parquet(P+f'g4_sim/g4_{a}_ear2_he055e49_pass2.parquet')
    print(a,'spark',d.spark.mean() , 'noev',d.event_id.isna().mean(), 'ntr',d.n_tracks.value_counts(normalize=True).to_dict())
    ok=(d.n_tracks>=1)&(d.x_ok==True)&(d.y_ok==True)&(d.x_tan_theta.abs()<.5)&(d.y_tan_theta.abs()<.5)
    s=d[ok]
    t=pd.read_parquet(P+'stage3_vt/tracks_run_145_stat090_0000.parquet'); t=t[(t.arm==a)]
    g=t[t.gated.fillna(False).astype(bool)&(t.t_since_flash_ns>25e6)]
    gg=g[(g.x_t0<=300)&(g.y_t0<=300)]
    gp=t[t.gated_reco.fillna(False).astype(bool)&(t.t_since_flash_ns>25e6)&(t.tanx_frozen.abs()<.5)&(t.tany_frozen.abs()<.5)]
    print(' data pre',len(gp),'gated',len(g),'t0',len(gg), 'digi t0<=300 both', ((s.x_t0<=300)&(s.y_t0<=300)).mean())
    q=[.05,.16,.25,.5,.75,.84,.95]
    for c in ('x_q_sum','y_q_sum','x_n_strips','x_t0','y_t0','x_n_candidates'):
        print(f'  {c:14s} data',gg[c].quantile(q).round(0).tolist(),' digi',s[c].quantile(q).round(0).tolist())
    w=gg[gg[f'wall_{a}'].astype('boolean').fillna(False).astype(bool)]
    print('  data wall-confirmed x_q',w.x_q_sum.quantile(q).round(0).tolist(),len(w)/len(gg))
    n=gg.groupby('event_id').size(); print('  n/ev',n.value_counts().to_dict())
    print('  digi xq vs edep_gap median', (s.x_q_sum/s.edep_gap*26).median())
