"""waveforms of bench long_run M3-clean events, det 6 (C) and 7 (D)"""
import sys,numpy as np,pandas as pd
R='/home/dylan/PycharmProjects/nTof_x17/';sys.path[:0]=[R,R+'mx_june_cosmic_qa',R+'cosmic_bench_analysis']
from qa_config import get_config
from wft import io as wio
for det,arm in(('3','A'),):
    cfg=get_config('sat_det3');t=pd.read_parquet(f'/media/ucla/work/ntof_pass2/gaps/bench/long_run_resist_490V_drift_1000V/mx17_{det}/bow_gate_table.parquet').reset_index()
    t=t[(t.Chi2X<1)&(t.Chi2Y<1)&(t.NClusX==4)&(t.NClusY==4)&(t.tan_ref_x.abs()<.6)&(t.tan_ref_y.abs()<.6)]
    pm=wio.strip_position_map(cfg)
    for p,f in(('x',cfg.MX17_FEU_X),('y',cfg.MX17_FEU_Y)):
        o=[];ns={}
        for fn in wio.subrun_files(cfg.BASE_PATH,cfg.RUN,cfg.SUB_RUN,f)[:4]:
            tag=wio.file_tag(fn);q=t[t.acq_tag==tag];rd=wio.FeuReader(fn);ns[tag]=rd.noise
            o+=[(tag,e,W.astype(np.float16)) for e,_,W in rd.iter_events(set(q.event_id.astype(int)))]
        k=t.drop_duplicates(['acq_tag','event_id']).set_index(['acq_tag','event_id']).loc[[(a,b) for a,b,_ in o]]
        np.savez_compressed(f'wf/bench_{arm}{p}.npz',tag=np.array([a for a,_,_ in o]),eid=np.array([b for _,b,_ in o]),W=np.array([c for *_,c in o]),pos=pm[f],noise=np.median(list(ns.values()),0),
          jx=k.tan_ref_x,jy=k.tan_ref_y,rx=k.ref_mesh_x,ry=k.ref_mesh_y);print(arm,p,len(o),o[0][2].shape,flush=True)
