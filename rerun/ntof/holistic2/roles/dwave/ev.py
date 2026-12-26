"""ev.py LIVEDIR(glob root) -- pass 2 against live_cm on the same acquisitions, both through build_tracks (same footing).  -> ev_tracks.parquet
LIVEDIR holds run_<r>/<sub>/D/<stem>.candidates.parquet + .meta.json"""
import sys,shutil,tempfile,glob,os,re,numpy as np,pandas as pd
from pathlib import Path
sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/stage3')
from sept26_prelim_analysis import build_tracks as BT
from quality_join import dca_source
S1=Path('/media/ucla/work/ntof_pass1/context_r2/stage1'); P2=Path('/media/ucla/work/ntof_pass2/stage2')
os.environ.setdefault('X17_TRIGTIME_DIR','/media/ucla/work/ntof_pass1/context_r2/trigtime')
def p2dir(run,sub): return (P2/'run104_D_L1'/run/sub/'D') if run=='run_104' else P2/run/sub/'D'
def build(run,sub,files,events=None):
    with tempfile.TemporaryDirectory(dir='.',prefix='.v_') as v:
        d=Path(v)/'mx17_D'; d.mkdir()
        for f in files:
            tag=re.search(r'(\d{6}_\d\dH\d\d_\d+)_D',f).group(1); c=pd.read_parquet(f)
            if 'acq_tag' not in c: c['acq_tag']=tag
            if events is not None: c=c[c.event_id.isin(events[tag] if isinstance(events,dict) else events)]
            c.to_parquet(d/f'events_{tag}.candidates.parquet',index=False); shutil.copy(f.replace('.candidates.parquet','.meta.json'),d/f'events_{tag}.meta.json')
        t,_=BT.build(run,sub,Path(v),stage1=S1/f'candidates_{run}_{sub}.parquet',allow=None,out_dir=None,k_arm={'D':1.0},write=False,tan_max_true=0.6,allow_y_fail=True)
    t['ms']=t.t_since_flash_ns/1e6; t['g']=t.gated.fillna(False).astype(bool); t['dca']=dca_source(t); t['wall']=t.wall_D.fillna(False).astype(bool); t['coinc']=t.coinc_D.fillna(False).astype(bool)
    t['amp']=np.minimum(t.x_q_sum/t.x_n_strips,t.y_q_sum/t.y_n_strips); return t
if __name__=='__main__':
    root=sys.argv[1]; out=[]; ev=None if len(sys.argv)<3 else {t:set(g.eventId) for t,g in pd.read_parquet(sys.argv[2]).groupby('tag')} if sys.argv[2].endswith('.parquet') else set(map(int,open(sys.argv[2]).read().split()))
    for d in sorted(glob.glob(f'{root}/run_*/*/D')):
        run,sub=d.split('/')[-3:-1]; fl=sorted(glob.glob(d+'/*.candidates.parquet')); f2=[str(p2dir(run,sub)/os.path.basename(f)) for f in fl]
        for n,q in (('live',fl),('pass2',f2)):
            t=build(run,sub,q,ev); t['mode']=n; out.append(t[t.g])
    T=pd.concat(out); T['ampn']=T.amp/T[(T['mode']=='pass2')&(T.ms>30)&T.wall].amp.median(); T.to_parquet(os.environ.get('EV_OUT','ev_tracks.parquet')); print(len(T))
