"""ev_ac.py [MODE ...] -- pass 2 against the test reconstructions of A and C on the same triggers (1-14 ms), both through build_tracks and the r28 cut -> ev_ac.parquet
Quality reference: median chi2/dof of the pass-2 late tracks x (test / pass 2 in 10-14 ms), because the window has no late tracks."""
import sys,shutil,tempfile,glob,os,re,numpy as np,pandas as pd
from pathlib import Path
sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/stage3')
os.environ.setdefault('X17_QUALITY_REF_LATE_MS','12'); os.environ.setdefault('X17_TRIGTIME_DIR','/media/ucla/work/ntof_pass1/context_r2/trigtime')
from sept26_prelim_analysis import build_tracks as BT
from wft.reco import quality_flags
from quality_join import dca_source,LOW_Q_BEFORE_MS,LOW_Q_ADC
S1=Path('/media/ucla/work/ntof_pass1/context_r2/stage1'); P2=Path('/media/ucla/work/ntof_pass2/stage2'); orig=BT._late_quality_medians
def times(run,sub):
    t=pd.read_parquet(f'/media/ucla/work/ntof_pass2/triggers/triggers_{run}_{sub}.parquet',columns=['event_id','t_since_flash_ns','intensity_e10','has_beam','in_bunch','is_flash','bunch']).drop_duplicates('event_id').set_index('event_id'); t['ms']=t.t_since_flash_ns/1e6; return t
def build(run,sub,arm,tag,f,ids,med):
    with tempfile.TemporaryDirectory(dir='.',prefix='.v_') as v:
        d=Path(v)/f'mx17_{arm}'; d.mkdir(); c=pd.read_parquet(f)
        if 'acq_tag' not in c: c['acq_tag']=tag
        c[c.event_id.isin(ids)].to_parquet(d/f'events_{tag}.candidates.parquet',index=False); shutil.copy(f.replace('.candidates.parquet','.meta.json'),d/f'events_{tag}.meta.json')
        BT._late_quality_medians=lambda *a:med
        t,_=BT.build(run,sub,Path(v),stage1=S1/f'candidates_{run}_{sub}.parquet',allow=None,out_dir=None,k_arm={arm:1.0},write=False,tan_max_true=0.5,allow_y_fail=True)
    t['ms']=t.t_since_flash_ns/1e6; t['dca']=dca_source(t); t['wall']=t['wall_'+arm].fillna(False).astype(bool); t['coinc']=t['coinc_'+arm].fillna(False).astype(bool)
    q=np.fmin(t.x_q_sum,t.y_q_sum)<LOW_Q_ADC; t['low']=~(np.fmin(t.x_n_sig5,t.y_n_sig5)>=1)|((t.ms<LOW_Q_BEFORE_MS)&q); t['g0']=t.gated.fillna(False).astype(bool); t['g']=t.g0&~t.low; return t
if __name__=='__main__':
    modes=sys.argv[1:] or ['ac','refit','live']; out=[]
    for f in sorted(glob.glob('out/*/run_*/*/*/*.candidates.parquet')):
        m,run,sub,arm=f.split('/')[1:5]; tag=re.search(r'(\d{6}_\d\dH\d\d_\d+)_',f).group(1)
        if m not in modes: continue
        p=str(P2/run/sub/arm/os.path.basename(f))
        if arm=='D' or not os.path.exists(p): print('no pass 2',p); continue
        tt=times(run,sub); ok=tt.has_beam&tt.in_bunch&~tt.is_flash; ids=set(tt.index[ok&(tt.ms>=1)&(tt.ms<14)]); ref=set(tt.index[ok&(tt.ms>=10)&(tt.ms<14)])
        c2=pd.read_parquet(p); c1=pd.read_parquet(f); L=orig(c2,run,sub); a=quality_flags(c1[c1.event_id.isin(ref)])[1]; b=quality_flags(c2[c2.event_id.isin(ref)])[1]; med={k:L[k]*a[k]/b[k] for k in 'xy'}
        for n,q,mm in ((m,f,med),('pass2',p,L)):
            if n=='pass2' and any((o['tag'].iloc[0]==tag)&(o.arm.iloc[0]==arm)&(o['mode'].iloc[0]=='pass2') for o in out if len(o)): continue
            t=build(run,sub,arm,tag,q,ids,mm); t['mode']=n; t['I']=tt.intensity_e10.reindex(t.event_id).to_numpy(); t['bunch']=tt.bunch.reindex(t.event_id).to_numpy(); out.append(t[t.g0]); print(n,run,tag,arm,'gated',int(t.g.sum()),{k:round(float(v),2) for k,v in mm.items()},flush=True)
    T=pd.concat(out); T=T[[c for c in T.columns if T[c].notna().any()]]
    for c in ('tag','run','subrun','arm'): T[c]=T[c].astype(str)
    T.to_parquet('ev_ac.parquet'); print(len(T))
