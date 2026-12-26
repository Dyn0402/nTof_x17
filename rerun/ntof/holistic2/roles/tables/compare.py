"""compare.py -- (1) 24 sub-runs, every old column, arm by arm: which differ from stage3_vt; (2) all 543: row count, key order, angles, positions and the rule for gated; (3) read through pass1_tracks with the override. -> compare.log"""
import glob,os,json,numpy as np,pandas as pd,pyarrow.parquet as pq,collections
S='/media/ucla/work/ntof_pass2/stage3_vt/'; N='stage3_r4/'; F=[os.path.basename(f) for f in sorted(glob.glob(S+'tracks_*.parquet'))]; assert sorted(os.path.basename(f) for f in glob.glob(N+'*.parquet'))==F; print('files',len(F))
def same(a,b):
    na,nb=a.isna().to_numpy(),b.isna().to_numpy()
    if (na!=nb).any(): return False
    a,b=a[~na],b[~nb]
    try: return bool((a.to_numpy(float)==b.to_numpy(float)).all())
    except (ValueError,TypeError): return bool((a.astype(str).to_numpy()==b.astype(str).to_numpy()).all())
R=collections.defaultdict(collections.Counter); sel=sorted(set(F[::27]+['tracks_run_104_stat090_0016.parquet','tracks_run_162_stat090_0009.parquet','tracks_run_139_stat090_0002.parquet']))
for f in sel:
    a=pd.read_parquet(S+f); b=pd.read_parquet(N+f,columns=list(a.columns))
    for x in 'ABCD':
        m=(a.arm==x).to_numpy()
        for c in a:
            if not same(a[c][m],b[c][m]): R[c][x]+=1
print('1. sub-runs compared',len(sel),'; columns that differ, number of sub-runs per arm:'); [print('  ',c,dict(v)) for c,v in R.items()]
K=['event_id','track_id','arm','tag','tanx','tany','x_local','y_local','gated','low_charge']; tot=collections.Counter()
for f in F:
    a=pd.read_parquet(S+f,columns=K); b=pd.read_parquet(N+f,columns=K+['gated_r3','hv_ok','b_quality','b_clean']); assert len(a)==len(b)
    for c in K:
        if c!='gated': assert same(a[c],b[c]),(f,c)
    g=a.gated.fillna(False).astype(bool).to_numpy(); assert (g==b.gated_r3.to_numpy()).all(); acd=(b.arm!='B').to_numpy(); assert (b.gated.to_numpy()[acd]==(g&b.hv_ok.to_numpy())[acd]).all(); beam='stat' in f
    if beam: assert (b.gated.to_numpy()[~acd]==(b.b_quality.isin(['I','II','III'])&b.b_clean).to_numpy(bool)[~acd]).all()
    else: assert (b.gated.to_numpy()==g).all()
    tot.update(rows=len(b),dropped_by_hv=int((acd&g&~b.gated.to_numpy()).sum()),B_old=int((g&~acd).sum())*beam,B_new=int((b.gated.to_numpy()&~acd).sum())*beam,B_both=int((b.gated.to_numpy()&g&~acd).sum())*beam)
print('2. all files agree;',dict(tot))
os.environ['X17_PASS1_VIEW']=os.path.abspath(N); from sept26_prelim_analysis import pass1_tracks as P; d=P.read(['run','arm','event_id','gated','tanx','t_arr_ns','b_quality','trig_arm'],runs=[145,149],arms=('A','B')); print('3. pass1_tracks reads',len(d),d.groupby('arm').gated.sum().to_dict())
