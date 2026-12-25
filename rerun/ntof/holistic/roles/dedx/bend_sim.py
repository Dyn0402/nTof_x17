"""bend_sim.py ARM NPERBIN JOBS [mu] -- 12B-library electrons that cross the full gap, stratified in kinetic energy, digitised on real noise (pass-2 recipe) and
reconstructed; then a curved fit per view.  Output bend_<arm>[_mu].parquet"""
import os,sys,json
P='/media/ucla/work/ntof_pass2'; R='/home/dylan/PycharmProjects/nTof_x17'; HERE=os.path.dirname(os.path.abspath(__file__))
os.environ.update(X17_G4_W_MESH='35.1',X17_W_STRIP='35.1',WORK_DATA='/media/ucla/work',WFT_BEAM_BASE=P+'/overlay_runs/',G4DIGI_OUT=HERE,G4DIGI_REDUCED='/media/dylan/data/x17/ntof_cosmics/g4_angle/neutrons_ear2_he055e49')
sys.path[:0]=[R,HERE]; os.chdir(R)
import numpy as np,pandas as pd,pyarrow.parquet as pq
from ntof_cosmics.g4_digi import run_digi as RD,digitise as DG
import bendfit
arm,N,J=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); MU='mu' in sys.argv; g4arm={'A':2,'C':3}[arm]; GAP={'A':27.7,'C':29.1}[arm]; ADC={'A':16.09}.get(arm)
_orig=DG.reco_event
def hook(eid,W,ftst):
    from wft import reco as wreco,model as wm
    f=wreco._worker_fit; box={}
    def ff(pl):
        r=f(pl); wins=pl[1]
        for p in 'xy':
            if not r.get(f'{p}_ok'): continue
            p0,w,t0=r[f'{p}_p0'],r[f'{p}_w'],r[f'{p}_t0']; L=[x for x in (wins.get(p) or []) if min(x['pos'])-1<=p0<=max(x['pos'])+1] or (wins.get(p) or [])
            if not L: continue
            try: b=bendfit.bend(max(L,key=lambda x:np.max(x['W'])),p,p0,w,t0,GAP/wreco._CAL.v_drift*1e3)
            except Exception as e: r[p+'_berr']=repr(e)[:100]; continue
            q=b.pop('q'); r[p+'_prof']=np.asarray(q,np.float32).tolist() if q is not None else None
            r.update({f'{p}_b_{k}':v for k,v in b.items()})
        r['v']=wreco._CAL.v_drift; r['_cand_n']=len(r.get('_cand') or []); return r
    wreco._worker_fit=ff
    try: return _orig(eid,W,ftst)
    finally: wreco._worker_fit=f
DG.reco_event=hook
def select():
    out=[];rng=np.random.default_rng(3); edges=[.3,.5,.8,1.2,1.7,2.4,3.4,4.6,6.5,9,13]; cnt=np.zeros(len(edges)-1,int)
    for job in range(10):
        f=pq.ParquetFile(f'{P}/g4lib2/steps_b12/b12_job{job:03d}.parquet')
        for g in range(f.num_row_groups):
            d=f.read_row_group(g).to_pandas(); d=d[(d.armID==g4arm)&(d.w>=35.1-GAP)&(d.w<=35.1)]
            a=d.groupby(['eventID','trackID']).agg(lo=('w','min'),hi=('w','max'),ke=('ke','max'),u0=('u','first'),u1=('u','last'),v0=('v','first'),v1=('v','last'),w0=('w','first'),w1=('w','last'),E=('edep','sum')).reset_index()
            a['tu']=(a.u1-a.u0)/(a.w1-a.w0); a['tv']=(a.v1-a.v0)/(a.w1-a.w0)
            a=a[(a.lo<35.1-GAP+1)&(a.hi>34.1)&(a.tu.abs()<.45)&(a.tv.abs()<.45)&(a.u0.abs()<150)&(a.v0.abs()<150)].drop_duplicates('eventID',keep=False)
            a['b']=np.digitize(a.ke,edges)-1; a=a[(a.b>=0)&(a.b<len(cnt))]; keep=[]
            for b,x in a.groupby('b'): n=min(N-cnt[b],len(x)); keep.append(x.head(max(n,0))); cnt[b]+=max(n,0)
            k=pd.concat(keep) if keep else a.head(0)
            if len(k): s=d.merge(k[['eventID','trackID']].rename(columns={'trackID':'prim'}),on='eventID'); s['eventID']+=job*10**6; out.append(s)
            if (cnt>=N).all(): break
        if (cnt>=N).all(): break
    print('per bin',cnt,flush=True); return pd.concat(out)
def truth(S):
    r=[]
    for e,d in S.groupby('eventID'):
        t=d[d.trackID==d.prim]; x=(t.w.to_numpy()-(35.1-GAP/2))/(GAP/2); o=dict(eventID=e,ke=t.ke.max(),E_prim=t.edep.sum(),E_all=d.edep.sum())
        X=np.c_[np.ones_like(x),x,x*x-1/3.]
        b=np.digitize(x,np.linspace(-1,1,12)); XX=np.array([X[b==i].mean(0) for i in np.unique(b)])
        for c in 'uv':
            y=t[c].to_numpy(); yy=np.array([y[b==i].mean() for i in np.unique(b)]); k=np.linalg.lstsq(XX,yy,rcond=None)[0]; o['s_'+c]=k[2]; o['ttan_'+c]=k[1]/(GAP/2)
        r.append(o)
    return pd.DataFrame(r)
def main():
    q,yx=(1710,1.041) if arm=='A' else (1789,1.014)
    a=RD.parser().parse_args(['muons' if MU else 'g4','--steps','x','--g4-arm',str(g4arm),'--arm',arm,'--bundle',f'{P}/g4_sim/bundles/{arm}_sim','--recipe','pass2','--n',str(N if MU else 0),'--seed','5','--t0-tracks',P+'/stage3_vt/tracks_run_145_stat090_0000.parquet','--q-x-median',str(q),'--yx',str(yx)])
    import re; a.adc_per_e=ADC or float(re.search(r'events, adc/e ([\d.]+)',open(f'{P}/g4_sim/g4_{arm}_ear2_he055e49_pass2.log').read()).group(1))
    if not MU:
        S=select(); T=truth(S); S['file']='b12'; S=S.drop(columns='prim').reset_index(drop=True); S['armID']=g4arm; RD._read_steps=lambda *x,**k:S; a.select='none'; a.n=10**9
    jobs,b,sp,st=RD.setup(a); out=RD.run(jobs,b,st,a.min_strips,J,sp)
    out=out.drop(columns=[c for c in ('_splits','_cand','_ladder') if c in out])
    if not MU: out=out.merge(T,on='eventID',how='left')
    out.to_parquet(f'{HERE}/bend_{arm}{"_mu" if MU else ""}.parquet'); print('done',len(out),out.filter(like='berr').notna().sum().to_dict())
main()
