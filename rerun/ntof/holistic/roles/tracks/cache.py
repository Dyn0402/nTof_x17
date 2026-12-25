"""cache.py -- compact copy of the good tracks (gated or gated_precut) and one row per trigger, all sub-runs.  Everything else in this folder reads these.
cache/trk_<arm>.parquet, cache/trg.parquet (one row per trigger of the stage-1 context: scintillator flags, time, bunch)."""
import sys,csv,re,numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq
from pathlib import Path
from sept26_prelim_analysis import pass1_tracks as P
O=Path(__file__).parent/'cache'
B=['gated','gated_precut','x_slope_reliable','y_slope_reliable','censored_window','d_faint','low_charge','d_hole','b_box','xy_time_ok','xy_balance_ok','t0_railed','x_split_child','y_split_child','x_rescued','y_rescued','x_isochronous','y_isochronous','angle_calibrated','coinc_A','coinc_B','coinc_C','coinc_D','wall_A','wall_B','wall_C','wall_D','plastic_A','plastic_B','plastic_C','plastic_D','x_quality_ok','y_quality_ok']
F=['x_local','y_local','tanx','tany','chi2dof_x','chi2dof_y','q_total','x_q_sum','y_q_sum','x_q_u50','y_q_u50','x_q_u90','y_q_u90','x_q_uend','y_q_uend','x_t0','y_t0','drift_len_mm','path_len_mm','dca_source_mm','target_x_mm','target_y_mm','target_z_mm','amp_norm','x_n_sig5','y_n_sig5','v_t','p0_x','p0_y','p0_z','d_x','d_y','d_z','x_cens_frac','y_cens_frac','x_dchi2','y_dchi2','dtc_ns','n_coinc_arms']
I=['x_n_strips','y_n_strips','x_n_seed','y_n_seed','x_n_candidates','y_n_candidates','n_cand_x','n_cand_y','x_n_dropped','y_n_dropped','x_n_flagged','y_n_flagged','track_id','x_rank','y_rank','x_ftst']
def main():
    reg={r['tag']:r for r in csv.DictReader(open('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv'))}
    W={}; S=P.campaign_schema(); n0={}
    cols=['run','subrun','tag','event_id','arm','bunch','t_since_flash_ns']+B+F+I
    for k,f in enumerate(P.files()):
        have=set(pq.read_schema(f).names); d=pq.read_table(f,columns=[c for c in cols if c in have]).to_pandas()
        g=d.gated.fillna(False).astype(bool); d=d[g|d.gated_precut.fillna(False).astype(bool)]
        o=pd.DataFrame(index=d.index); o['run']=d.run.astype(str).str[4:].astype('int16')
        t=d.tag.astype(str); o['tag']=t; o['cosmic']=t.map(lambda s:reg[s]['rclass']=='cosmic' if s in reg else False); 
        o['h']=pd.to_datetime(t.map(lambda s:reg[s]['t_local'] if s in reg else None)).sub(pd.Timestamp('2026-07-26')).dt.total_seconds()/3600+t.str[-3:].astype(int)*0/60
        o['h']=o.h.astype('float32'); o['ev']=d.event_id.astype('int32'); o['bunch']=d.bunch.fillna(-1).astype('int32') if 'bunch' in d else -1
        o['ms']=(d.t_since_flash_ns/1e6).astype('float64') if 't_since_flash_ns' in d else np.nan
        for c in B: o[c]=d[c].astype('boolean').fillna(False).astype(bool) if c in d else False
        for c in F: o[c]=d[c].astype('float32') if c in d else np.float32(np.nan)
        for c in I: o[c]=d[c].fillna(-1).clip(-1,32000).astype('int16') if c in d else np.int16(-1)
        for a,q in o.groupby(d.arm.astype(str)):
            T=pa.Table.from_pandas(q,preserve_index=False)
            if a not in W: W[a]=pq.ParquetWriter(O/f'trk_{a}.parquet',T.schema,compression='snappy')
            W[a].write_table(T.cast(W[a].schema)); n0[a]=n0.get(a,0)+len(q)
        if k%50==0: print(k,n0,flush=True)
    for w in W.values(): w.close()
    print(n0)
def trg():
    w=None;n=0
    D=Path('/media/ucla/work/ntof_pass1/context_r2')
    C=['eventId','run','tag','bunch','is_flash','matched','n_coinc_arms','n_wall_arms','A_strips','B_strips','C_strips','D_strips','n_clean','n_hits']+[f'{k}_{a}' for k in('coinc','wall','plastic','liq') for a in 'ABCD']
    for f in sorted(D.glob('stage1/candidates_*.parquet')):
        d=pq.read_table(f,columns=[c for c in C if c in pq.read_schema(f).names]).to_pandas(); s=f.stem[len('candidates_'):]
        t=D/f'trigtime/trigtime_{s}.parquet'
        d['ms']=np.nan
        if t.exists():
            q=pd.read_parquet(t,columns=['eventId','t_dream_ns','t_pred_ns','matched']).drop_duplicates('eventId').set_index('eventId'); d['ms']=d.eventId.map(q.t_dream_ns)/1e6
        d['run']=d.run.astype(str).str[4:].astype('int16'); d['tag']=d.tag.astype(str); d['eventId']=d.eventId.astype('int32')
        T=pa.Table.from_pandas(d,preserve_index=False)
        if w is None: w=pq.ParquetWriter(O/'trg.parquet',T.schema)
        w.write_table(T.select(w.schema.names).cast(w.schema)); n+=len(d)
    w.close(); print('triggers',n)
{'trk':main,'trg':trg}[sys.argv[1]]()
