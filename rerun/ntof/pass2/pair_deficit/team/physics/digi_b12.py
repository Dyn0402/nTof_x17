"""redigi.py -- re-digitise the Geant4 events behind r2 (same_arm pairs, |tan|<0.5, all and triggered) and triggered singles, through the
same pass-2 digi setup as run_pass2.sh, keeping EVERY reconstructed candidate (t0, chi2, n_sig5, q...) so the data's cuts can be applied.
  redigi.py A|C pairs|singles N jobs"""
import os, sys, json
P='/media/ucla/work/ntof_pass2'; D='/media/dylan/data/x17/ntof_cosmics'
os.environ.update(X17_G4_W_MESH='35.1',X17_W_STRIP='35.1',WORK_DATA='/media/ucla/work',WFT_BEAM_BASE=P+'/overlay_runs/',G4DIGI_OUT=P+'/pair5/team/physics/digi',G4DIGI_REDUCED=D+'/g4_angle/neutrons_ear2_he055e49')
R='/home/dylan/PycharmProjects/nTof_x17'; sys.path.insert(0,R); os.chdir(R)
import numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from ntof_cosmics.g4_digi import run_digi as RD, digitise as DG
from ntof_tracking import wft_beam as WB
arm,what,N,J=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); g4arm={'A':2,'C':3}[arm]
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
    S=pd.read_parquet(P+'/pair5/team/physics/b12_steps.parquet'); S=S[S.w>=35.1-{'A':27.7,'C':29.1}[arm]].copy(); S['armID']=g4arm; S['file']=S.kind
    if N>0:
        ids=S[S.kind!='pair'].drop_duplicates('g').groupby('kind').g.head(N); S=S[(S.kind=='pair')|S.g.isin(ids)]
    S=S.drop(columns=['g','kind']).reset_index(drop=True); S['eventID']=S.eventID%2_000_000_000; keys=set(zip(S.file,S.eventID)); print('events',len(keys),flush=True)
    tr0=S.groupby(['file','eventID']).time.transform('min'); S['late']=(S.time-tr0)>1e6
    print('late (>1 ms) step share',S.late.mean(),'events with late',S[S.late].groupby(['file','eventID']).ngroups,flush=True)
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
    lepton_lines(S[~S.late]).to_parquet(f'{P}/pair5/team/physics/digi/b12_{arm}_lep.parquet')
    out.to_parquet(f'{P}/pair5/team/physics/digi/b12_{arm}.parquet'); print('done',len(out),flush=True)
main()
