"""digitise_b12.py A|C <processes> <dir of select_b12.py> [max events] -- (copy of rerun/ntof/pass2/pair_deficit/b12_sample/digitise.py: own folder, own arm only) the selected 12B events (select_steps.py) through the digitiser on real noise triggers and the pass-2 reconstruction, keeping every candidate so that the data's cuts can be applied.  From team/physics/digi_b12.py."""
import os, sys, json
P='/media/ucla/work/ntof_pass2'; OUT=os.path.abspath(sys.argv[3]); D='/media/dylan/data/x17/ntof_cosmics'
os.environ.update(X17_G4_W_MESH='35.1',X17_W_STRIP='35.1',WORK_DATA='/media/ucla/work',WFT_BEAM_BASE=P+'/overlay_runs/',G4DIGI_OUT=os.path.abspath(sys.argv[3]),G4DIGI_REDUCED=D+'/g4_angle/neutrons_ear2_he055e49')
R='/home/dylan/PycharmProjects/nTof_x17'; sys.path.insert(0,R); os.chdir(R)
import numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from ntof_cosmics.g4_digi import run_digi as RD, digitise as DG
from ntof_tracking import wft_beam as WB
arm,J=sys.argv[1],int(sys.argv[2]); g4arm={'A':2,'C':3}[arm]
_orig=DG.reco_event
def reco_keep(eid,W,ftst):
    from wft import reco as wreco
    f=wreco._worker_fit; box={}
    def ff(pl):
        r=f(pl); box['c']=[dict(c) for c in (r.get('_cand') or [])]; return r
    wreco._worker_fit=ff
    try: r=_orig(eid,W,ftst)
    finally: wreco._worker_fit=f
    if r is not None:
        ks=('plane','rank','track_id','track_gated','p0','tan_theta','t0','q_sum','q_u50','n_strips','n_flagged_strips','n_sig5','chi2','dof','plausible','slope_reliable','quality_ok','split_child')
        r['cand']=json.dumps([{k:(c[k].item() if hasattr(c.get(k),'item') else c.get(k)) for k in ks if k in c} for c in box.get('c',[])],default=str)
    return r
DG.reco_event=reco_keep
def main():
    q,yx=(1710,1.041) if arm=='A' else (1789,1.014)
    a=RD.parser().parse_args(['g4','--steps','x','--g4-arm',str(g4arm),'--arm',arm,'--bundle',f'{P}/g4_sim/bundles/{arm}_sim','--recipe','pass2','--n','0','--seed','5','--t0-tracks',P+'/stage3_vt/tracks_run_145_stat090_0000.parquet','--q-x-median',str(q),'--yx',str(yx)])
    S=pd.read_parquet(OUT+'/steps.parquet'); S=S[(S.armID==g4arm)&(S.w>=35.1-{'A':27.7,'C':29.1}[arm])].copy(); S['eventID']=(S.file.str[-3:].astype(int)*10**6+S.eventID.to_numpy())*4+S.armID; S['armID']=g4arm; S['file']=S.kind
    S=S.drop(columns=['kind']).reset_index(drop=True); print('events',S.groupby(['file','eventID']).ngroups,flush=True)
    if len(sys.argv)>4: S=S[S.eventID.isin(np.random.default_rng(1).permutation(S.eventID.unique())[:int(sys.argv[4])])].reset_index(drop=True)
    RD._read_steps=lambda f,g,good=None: S
    a.select='none'; a.n=10**9; a.adc_per_e=float({'A':16.09}.get(arm,0)) or None
    if a.adc_per_e is None:
        import re; a.adc_per_e=float(re.search(r'events, adc/e ([\d.]+)',open(f'{P}/g4_sim/g4_{arm}_ear2_he055e49_pass2.log').read()).group(1))
    jobs,b,sp,st=RD.setup(a)
    out=RD.run(jobs,b,st,a.min_strips,J,sp)
    out['trig']=True
    for c in ('_splits',): 
        if c in out: out=out.drop(columns=c)
    from ntof_cosmics.g4_digi.pair_response import lepton_lines
    lepton_lines(S).to_parquet(f'{OUT}/b12_{arm}_lep.parquet')
    out.to_parquet(f'{OUT}/b12_{arm}.parquet'); print('done',len(out),flush=True)
main()
