"""r2/digi_t.py A|C -- the same digitised 12B events as b12_sample/digitise.py (same job list and seeds), only those with two selected tracks plus 150 single-track events, now keeping q_profile and ftst of every candidate -> r2/digi_A.parquet"""
import os,sys,json; P='/media/ucla/work/ntof_pass2'; D='/media/dylan/data/x17/ntof_cosmics'; H=P+'/holistic/pairs/'
os.environ.update(X17_G4_W_MESH='35.1',X17_W_STRIP='35.1',WORK_DATA='/media/ucla/work',WFT_BEAM_BASE=P+'/overlay_runs/',G4DIGI_OUT=H+'r2',G4DIGI_REDUCED=D+'/g4_angle/neutrons_ear2_he055e49',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
R='/home/dylan/PycharmProjects/nTof_x17'; sys.path.insert(0,R); os.chdir(R)
import numpy as np,pandas as pd,re; from ntof_cosmics.g4_digi import run_digi as RD,digitise as DG
arm=sys.argv[1]; nj=int(sys.argv[2]) if len(sys.argv)>2 else 1; g4arm={'A':2,'C':3}[arm]; _o=DG.reco_event
def keep(eid,W,ftst):
    from wft import reco as wreco
    f=wreco._worker_fit; box={}
    def ff(pl): r=f(pl); box['c']=[dict(c) for c in (r.get('_cand') or [])]; return r
    wreco._worker_fit=ff
    try: r=_o(eid,W,ftst)
    finally: wreco._worker_fit=f
    if r is not None:
        ks=('plane','rank','track_id','track_gated','p0','tan_theta','t0','q_sum','n_strips','n_flagged_strips','n_sig5','q_profile','split_child','rescued')
        cv=lambda v: v.tolist() if hasattr(v,'tolist') else (v.item() if hasattr(v,'item') else v)
        r['cand']=json.dumps([{**{k:cv(c.get(k)) for k in ks if k in c},'ftst':int(ftst[c['plane']])} for c in box.get('c',[])],default=str)
    return r
DG.reco_event=keep
q,yx=(1710,1.041) if arm=='A' else (1789,1.014)
a=RD.parser().parse_args(['g4','--steps','x','--g4-arm',str(g4arm),'--arm',arm,'--bundle',f'{P}/g4_sim/bundles/{arm}_sim','--recipe','pass2','--n','0','--seed','5','--t0-tracks',P+'/stage3_vt/tracks_run_145_stat090_0000.parquet','--q-x-median',str(q),'--yx',str(yx)])
S=pd.read_parquet(P+'/g4lib2/b12_digi/steps.parquet'); S=S[S.w>=35.1-{'A':27.7,'C':29.1}[arm]].copy(); S['eventID']=(S.file.str[-3:].astype(int)*10**6+S.eventID.to_numpy())*4+S.armID; S['armID']=g4arm; S['file']=S.kind; S=S.drop(columns=['kind']).reset_index(drop=True)
RD._read_steps=lambda f,g,good=None:S
a.select='none'; a.n=10**9; a.adc_per_e=16.09 if arm=='A' else float(re.search(r'events, adc/e ([\d.]+)',open(f'{P}/g4_sim/g4_C_ear2_he055e49_pass2.log').read()).group(1))
jobs,b,sp,st=RD.setup(a); X=pd.read_parquet(H+'cache/sim_tracks.parquet'); X=X[X.arm==arm]; g=X.groupby(['file','eventID']).size(); two=set(g.index[g>=2]); one=set(g[g==1].sample(150,random_state=1).index)
j=[x for x in jobs if (x['truth']['file'],x['truth']['eventID']) in two|one]; 
if len(sys.argv)>3: j=j[:int(sys.argv[3])]
print('run',len(j),flush=True); o=RD.run(j,b,st,a.min_strips,nj,sp); o=o[['file','eventID','event_id','x_ftst','y_ftst','cand']] ; o.to_parquet(H+f'r2/digi_{arm}{"_t" if len(sys.argv)>3 else ""}.parquet'); print('done',len(o))
