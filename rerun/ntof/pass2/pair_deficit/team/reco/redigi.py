"""redigi.py -- re-digitise the Geant4 events behind r2 (same_arm pairs, |tan|<0.5, all and triggered) and triggered singles, through the
same pass-2 digi setup as run_pass2.sh, keeping EVERY reconstructed candidate (t0, chi2, n_sig5, q...) so the data's cuts can be applied.
  redigi.py A|C pairs|singles N jobs"""
import os, sys, json
P='/media/ucla/work/ntof_pass2'; D='/media/dylan/data/x17/ntof_cosmics'
os.environ.update(X17_G4_W_MESH='35.1',X17_W_STRIP='35.1',WORK_DATA='/media/ucla/work',WFT_BEAM_BASE=P+'/overlay_runs/',G4DIGI_OUT=P+'/pair5/team/reco/out',G4DIGI_REDUCED=D+'/g4_angle/neutrons_ear2_he055e49')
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
    G=P+'/g4_sim/same_arm/out/'
    if what=='pairs':
        p=pd.read_parquet(G+'g4_pairs.parquet',columns=['file','event','arm','trig','tu1','tv1','tu2','tv2'])
        p=p[(p.arm==arm)&(p[['tu1','tv1','tu2','tv2']].abs()<.5).all(axis=1)]
        ev=p.groupby(['file','event']).trig.max().reset_index()
        ev=ev.sort_values('trig',ascending=False,kind='stable').head(N)
    else:
        s=pd.read_parquet(G+'g4_singles.parquet'); s=s[(s.arm==arm)&s.trig&(s.tu.abs()<.5)&(s.tv.abs()<.5)]
        c=s.groupby(['file','event']).size(); ev=c[c==1].reset_index()[['file','event']].sample(N,random_state=3).assign(trig=True)
    keys=set(zip(ev.file,ev.event)); trig=dict(zip(zip(ev.file,ev.event),ev.trig))
    q,yx=(1710,1.041) if arm=='A' else (1789,1.014)
    a=RD.parser().parse_args(['g4','--steps','x','--g4-arm',str(g4arm),'--arm',arm,'--bundle',f'{P}/g4_sim/bundles/{arm}_sim','--recipe','pass2','--n','0','--seed','5','--t0-tracks',P+'/stage3_vt/tracks_run_145_stat090_0000.parquet','--q-x-median',str(q),'--yx',str(yx)])
    # same setup code; only the event list is ours: feed our steps through the REDUCED/keys interface
    S=[]
    for f in sorted({k[0] for k in keys}):
        S.append(RD._read_steps(f'{D}/g4_digi/steps_ear2_he055e49/s{f[-3:]}.parquet',g4arm,{k for k in keys if k[0]==f}))
    S=pd.concat(S,ignore_index=True); print('steps',len(S),'events',S.groupby(['file','eventID']).ngroups,'of',len(keys),flush=True)
    tr0=S.groupby(['file','eventID']).time.transform('min'); S['late']=(S.time-tr0)>1e6
    print('late (>1 ms) step share',S.late.mean(),'events with late',S[S.late].groupby(['file','eventID']).ngroups,flush=True)
    RD._read_steps=lambda f,g,good=None: S
    a.select='none'; a.n=10**9; a.adc_per_e=float({'A':16.09}.get(arm,0)) or None
    if a.adc_per_e is None:
        import re; a.adc_per_e=float(re.search(r'events, adc/e ([\d.]+)',open(f'{P}/g4_sim/g4_{arm}_ear2_he055e49_pass2.log').read()).group(1))
    jobs,b,sp,st=RD.setup(a)
    out=RD.run(jobs,b,st,a.min_strips,J,sp)
    out['trig']=[bool(trig[(f,e)]) for f,e in zip(out.file,out.eventID)]
    for c in ('_splits',): 
        if c in out: out=out.drop(columns=c)
    from ntof_cosmics.g4_digi.pair_response import lepton_lines
    lepton_lines(S[~S.late]).to_parquet(f'{P}/pair5/team/reco/out/{what}_{arm}_lep.parquet')
    out.to_parquet(f'{P}/pair5/team/reco/out/{what}_{arm}.parquet'); print('done',len(out),flush=True)
main()
