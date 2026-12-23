"""Raw strip speed: charge centroid per 60 ns sample of the main cluster. extract (data) / simulate."""
import sys,os,glob
os.environ.setdefault('X17_G4_W_MESH','35.1'); os.environ.setdefault('X17_W_STRIP','35.1')
from pathlib import Path
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
R=Path('/home/dylan/PycharmProjects/nTof_x17'); W0=Path('/media/ucla/work'); H=Path(__file__).parent
sys.path[:0]=[str(R),str(R/'rerun/model_audit/followups/fa_gas_v_tilt'),str(R/'rerun/ntof'),str(R/'rerun/ntof/pass2/gaps')]
def row(W,noise,pos):
    import colsum
    r=colsum.cluster(W,noise,pos,np.zeros(512,bool))
    if r is None: return None
    ch=r[0]; A=W[ch]; S=A.sum(0); M=(A*pos[ch][:,None]).sum(0)     # first moment per sample (not clipped: noise averages out)
    return r[1],r[2],r[3],r[4],r[5],S,M
def _file(a):
    from wft import io as wio
    f,pos,want,tag=a; rd=wio.FeuReader(f); o=[]
    for e,ft,W in rd.iter_events(want):
        r=row(W,rd.noise,pos)
        if r: o.append((tag,e,*r))
    return o
def pack(o,f,**k):
    np.savez_compressed(f,tag=np.array([x[0] for x in o]),eid=np.array([x[1] for x in o]),**{n:np.array([x[i+2] for x in o]) for i,n in enumerate(('nsig','ncl','cen','rms','smax','S','M'))},**k)
def extract(arm,run,sub,base,jobs=3):
    os.environ['WFT_BEAM_BASE']=base
    from ntof_tracking import wft_beam as wb; from wft import io as wio
    cfg=wb.beam_config(arm,run,sub); pm=wio.strip_position_map(cfg)
    for p,feu in (('x',cfg.MX17_FEU_X),('y',cfg.MX17_FEU_Y)):
        T=[]
        for f in wio.subrun_files(base,run,sub,feu):
            t=wio.file_tag(f); z=W0/f'ntof_pass1/vt_npz/{run}/{sub}/vt_{run}_{sub}_{t}_{arm}.npz'
            if z.exists(): T.append((f,pm[feu],set(np.load(z)['eid'].tolist()),t))
        with ProcessPoolExecutor(jobs) as ex: o=[r for q in ex.map(_file,T) for r in q]
        pack(o,H/f'raw_{run}_{sub}_{arm}{p}.npz'); print(arm,sub,p,len(T),len(o),flush=True)
# ---- simulation, with full production reco on the same waveforms
def _one(j):
    from ntof_cosmics.g4_digi import digitise as DG
    rng=np.random.default_rng(j['seed']); st=DG.straight_steps(rng,j['u'],j['v0'],j['tu'],j['tv'])
    W=DG.digitise_event(st,j['ov'],j['t0'],j['adc'],j['split'],j['v'],rng); out={'tu':j['tu'],'tv':j['tv'],'u':j['u'],'v0':j['v0']}
    raw={p:row(W[p],DG._ST['noise'][p],DG._ST['pos_maps'][p]) for p in 'xy'}
    r=None
    if j['reco']:
        try: r=DG.reco_event(1,W,dict(x=j['ov']['ftst_x'],y=j['ov']['ftst_y']))
        except Exception as e: r={'error':repr(e)}
    return out,raw,r
def _init(b,state,gap):
    from ntof_cosmics.g4_digi import digitise as DG
    DG.worker_init(b,state,3); DG.GAP_MM=gap
def simulate(arm,gap,v,n,q,dt,out,jobs=2,ovrun='run_145',ovsub='stat090_0000',ovtag='260805_14H06_000',seed=1,reco=True):
    os.environ['WFT_BEAM_BASE']=f'{W0}/ntof_pass2/overlay_runs/' if ovrun=='run_145' else f'{W0}/ntof_pass1/runs/'
    from ntof_cosmics.g4_digi import digitise as DG; from ntof_cosmics.g4_digi.sim_bundle import build; from wft.calib import CalibrationBundle
    import ntof_recipe as NR
    NR.install(arm,'pass2'); kind='beam' if ovrun=='run_145' else 'cos'; b=H/f'bundles/{arm}_{kind}'
    if not (b/'bundle.json').exists(): build(str(W0/f'ntof_pass1/bundles/pf/{arm}_E2_{kind}'),str(b))
    cal=CalibrationBundle.load(str(b)); pin={int(k):float(x) for k,x in cal.t0_abs['x'].items()}
    ov=DG.Overlay(arm,ovrun,ovsub,ovtag); st=ov.state(); rng=np.random.default_rng(seed)
    q0,yx={'A':(1710.,1.041),'C':(1789.,1.014),'D':(1750.,1.03)}[arm]; sp=1/(1+yx); adc=q*q0/(224*sp); print(arm,'overlay events',len(ov.events),'v_b',cal.v_drift,flush=True)
    J=[dict(u=rng.uniform(-120,120),v0=rng.uniform(-60,60),tu=rng.uniform(-.5,.5),tv=rng.uniform(-.5,.5),ov=ov.events[i%len(ov.events)],t0=pin.get(int(ov.events[i%len(ov.events)]['ftst_x']),-10.)+rng.normal(dt,12),
        adc=adc,split=sp,v=v,reco=reco,seed=int(rng.integers(1<<31))) for i in range(n)]
    with ProcessPoolExecutor(jobs,initializer=_init,initargs=(str(b),st,gap)) as ex: Q=list(ex.map(_one,J,chunksize=8))
    for p in 'xy':
        o=[('sim',i,*q[1][p]) for i,q in enumerate(Q) if q[1][p]]; ii=[x[1] for x in o]; pack(o,H/f'{out}_{arm}{p}.npz',tan=np.array([Q[i][0]['tu' if p=='x' else 'tv'] for i in ii]),gap=gap,v=v)
    pd.DataFrame([{**q[0],**{k:x for k,x in (q[2] or {}).items() if np.isscalar(x)}} for q in Q]).to_parquet(H/f'{out}_{arm}_reco.parquet'); print(out,arm,gap,v,'done',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='extract': extract(sys.argv[2],'run_149',sys.argv[3],str(W0/'ntof_pass1/runs')+'/')
    else:
        a=sys.argv[2:]; simulate(a[0],float(a[1]),float(a[2]),int(a[3]),float(a[4]),float(a[5]),a[6])
