"""digitise.py A|C <jobs> -- the selected 12B events (select_steps.py) through the digitiser on real noise triggers and the pass-2 reconstruction, keeping every candidate so that the data's cuts can be applied.  From team/physics/digi_b12.py."""
import os, sys, json
P='/media/ucla/work/ntof_pass2'; D='/media/dylan/data/x17/ntof_cosmics'
os.environ.update(X17_G4_W_MESH='35.1',X17_W_STRIP='35.1',WORK_DATA='/media/ucla/work',WFT_BEAM_BASE=P+'/overlay_runs/',G4DIGI_OUT=P+'/holistic9/colbias/dg',G4DIGI_REDUCED=D+'/g4_angle/neutrons_ear2_he055e49')
R='/home/dylan/PycharmProjects/nTof_x17'; sys.path.insert(0,R); os.chdir(R)
import numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from ntof_cosmics.g4_digi import run_digi as RD, digitise as DG
from ntof_tracking import wft_beam as WB
arm,J=sys.argv[1],int(sys.argv[2]); g4arm={'A':2,'C':3,'D':3}[arm]; SHIFTS=[float(v) for v in sys.argv[3].split(',')]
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
    S=pd.read_parquet(P+'/g4lib2/b12_digi/steps.parquet'); S=S[S.w>=35.1-{'A':27.7,'C':29.1,'D':26.7}[arm]].copy(); S['k0']=(S.file.str[-3:].astype(int)*10**6+S.eventID.to_numpy())*4+S.armID
    T=pd.read_parquet(P+'/g4lib2/b12_digi/b12_C.parquet',columns=['eventID','file','dom_share','dom_ke_gap','u_mesh','tan_u','tan_v','w_lo','w_hi']); SH={'C':11.1,'D':2.7}[arm]; lo,hi={'C':(0,62),'D':(-20,62)}[arm]
    T=T[(T.dom_share>.8)&(T.dom_ke_gap>2.5)&(T.tan_u.abs()<.5)&(T.tan_v.abs()<.5)&(T.w_hi-T.w_lo>20)&(T.u_mesh+SH).between(lo,hi)&((arm=='C')|~(T.u_mesh+SH).between(0,18))]; S=S[S.k0.isin(T.eventID)]; L=[]
    for r,x in enumerate(SHIFTS): q=S.copy(); q['u']=q.u+SH+x; q['eventID']=q.k0*8+r; L.append(q)
    S=pd.concat(L,ignore_index=True); S['armID']=g4arm; S['file']=S.kind; S=S.drop(columns=['kind','k0']); print('events',S.groupby(['file','eventID']).ngroups,flush=True)
    RD._read_steps=lambda f,g,good=None: S
    a.select='none'; a.n=10**9; a.adc_per_e=float({'A':16.09,'D':16.09}.get(arm,0)) or None
    if a.adc_per_e is None:
        import re; a.adc_per_e=float(re.search(r'events, adc/e ([\d.]+)',open(f'{P}/g4_sim/g4_{arm}_ear2_he055e49_pass2.log').read()).group(1))
    jobs,b,sp,st=RD.setup(a)
    out=RD.run(jobs,b,st,a.min_strips,J,sp)
    out['trig']=True
    for c in ('_splits',): 
        if c in out: out=out.drop(columns=c)
    from ntof_cosmics.g4_digi.pair_response import lepton_lines
    lepton_lines(S).to_parquet(f'{P}/holistic9/colbias/dg/b12_{arm}_lep.parquet')
    out.to_parquet(f'{P}/holistic9/colbias/dg/b12_{arm}.parquet'); print('done',len(out),flush=True)
main()
