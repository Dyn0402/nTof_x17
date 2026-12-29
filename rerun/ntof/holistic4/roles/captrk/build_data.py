"""build_data.py -- all gated tracks of A, C (and D) 3-76 ms after the flash, runs >= 84, stage3_r5 -> trk.parquet (one row per track)"""
import re,glob,numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq; from sept26_prelim_analysis import pass1_tracks as p1
C='run tag event_id arm x_local y_local tanx tany q_total q_rel x_t0 y_t0 t_since_flash_ns gated angle_calibrated point_like corner_fake low_charge trig_this_arm trig_A trig_B trig_C trig_D wall_mv_this_arm plastic_mv_this_arm t_arr_ns path_len_mm intensity_e10 bunch ntof_run in_bunch has_beam hv_ok f_min pred_sipm_s_mm wall_group_this_arm'.split()
ct=set(p1.cosmic_tags()); W=None; n=0
for f in p1.files():
    r=int(re.search(r'run_(\d+)',f.name).group(1))
    if r<84: continue
    have=set(pq.read_schema(f).names); d=pq.read_table(f,columns=[c for c in C if c in have],filters=[('arm','in',['A','C','D']),('gated','=',True)]).to_pandas()
    if 't_since_flash_ns' not in d: continue
    d=d[~d.tag.isin(ct)]; d['ms']=d.pop('t_since_flash_ns').astype(float)/1e6; d=d[d.ms.between(1.05,76)&d.angle_calibrated.fillna(False).astype(bool)]
    if not len(d): continue
    d['nrun']=np.int16(r); 
    for k in [c for c in d if c.startswith(('trig_','point_','corner','low_','gated','in_b','has_b','hv'))]: d[k]=d[k].fillna(False).astype(bool)
    for k in d.select_dtypes('float64'): d[k]=d[k].astype('float32') if k!='ms' else d[k]
    for k in C: 
        if k!='t_since_flash_ns' and k not in d: d[k]=np.nan
    d=d.drop(columns=['run','gated','angle_calibrated']); t=pa.Table.from_pandas(d.astype({'tag':str,'arm':str}),preserve_index=False)
    if W is None: W=pq.ParquetWriter('trk.parquet',t.schema)
    W.write_table(t.cast(W.schema)); n+=len(d)
W.close(); print(n)
