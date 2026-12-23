#!/usr/bin/env python3
"""simulated muons on REAL BEAM-OFF noise of run_149 (gap_closure.py used beam triggers of run_145), box fit input + full production reco.
 --gap G --v V [--slant s mm/mm, gap = G + s*u; v follows --alpha: v = V (G/gap)^alpha] [--atten L1 [--atten2 L2 for u>0]] [--q 1] [--q2 ratio for u>0] [--reco]"""
import argparse,os,sys
os.environ.setdefault('X17_G4_W_MESH','35.1'); os.environ.setdefault('X17_W_STRIP','35.1'); os.environ['WFT_BEAM_BASE']='/media/ucla/work/ntof_pass1/runs/'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
R='/home/dylan/PycharmProjects/nTof_x17'; H=Path(__file__).resolve().parent
sys.path[:0]=[R,R+'/rerun/model_audit/followups/fa_gas_v_tilt',R+'/rerun/ntof']
QX={'A':(1710.,1.041),'C':(1789.,1.014),'D':(1750.,1.03)}
def one(j):
    import colsum,pandas as pd
    from ntof_cosmics.g4_digi import digitise as DG
    rng=np.random.default_rng(j['seed']); L=j['gap']; n=rng.poisson(2.7*L*np.sqrt(1+j['tu']**2+j['tv']**2)); w=rng.uniform(DG.W_MESH-L,DG.W_MESH,n)
    nn=np.arange(1,51); p=1/nn**2; sz=rng.choice(nn,n,p=p/p.sum()); d=DG.W_MESH-w
    st=pd.DataFrame(dict(u=j['u']-j['tu']*d,v=j['v0']-j['tv']*d,w=w,edep=sz*DG.W_ION*(np.exp(-d/j['atten']) if j['atten']>0 else 1.),time=0.))
    if j['dead']:
        from wft import model as wm
        for p in 'xy': wm.GAIN[p]=np.array(wm.GAIN[p],float); wm.GAIN[p][DEAD[p]]=0.
    W=DG.digitise_event(st,j['ov'],j['t0'],j['adc'],j['split'],j['v'],rng); o=dict(tu=j['tu'],tv=j['tv'],u=j['u'],v0=j['v0'],gap=L,v=j['v'])
    for p in 'xy':
        r=colsum.cluster(W[p],DG._ST['noise'][p],DG._ST['pos_maps'][p],np.zeros(512,bool)); o[p]=None if r is None else (r[1],r[2],r[4],r[5],W[p][r[0]].sum(0))
    if j['reco']:
        try: r=DG.reco_event(j['eid'],W,dict(x=j['ov']['ftst_x'],y=j['ov']['ftst_y'])) or {}
        except Exception as e: r={}; o['err']=repr(e)[:80]
        o['r']={k:r.get(k,np.nan) for k in ('n_tracks','x_ok','y_ok','x_quality_ok','y_quality_ok','x_n_candidates','y_n_candidates','x_tan_theta','y_tan_theta')}
    return o
DEAD={}
def init(b,state):
    import json
    d=json.load(open(b+'/bundle.json')).get('dead') or {}; DEAD.update({p:[int(c) for c in d.get(p,[]) if 0<=int(c)<512] for p in 'xy'})
    from ntof_cosmics.g4_digi import digitise as DG
    DG.worker_init(b,state,3)
def main():
    a=argparse.ArgumentParser(); A=a.add_argument
    A('arm'); A('--gap',type=float,required=True); A('--v',type=float,required=True); A('--slant',type=float,default=0.); A('--alpha',type=float,default=.72); A('--atten',type=float,default=0.); A('--atten2',type=float); A('--q',type=float,default=1.); A('--q2',type=float,default=1.); A('--n',type=int,default=1500); A('--jobs',type=int,default=3); A('--dead',action='store_true'); A('--reco',action='store_true'); A('--seed',type=int,default=1); A('--sub',default='cosbounce_cos_0000'); A('--out',required=True); a=a.parse_args()
    from ntof_cosmics.g4_digi import digitise as DG
    from ntof_cosmics.g4_digi.sim_bundle import build
    from wft.calib import CalibrationBundle
    import ntof_recipe as NR
    NR.install(a.arm,'pass2'); b=H/f'bundles/{a.arm}_sim_cos'
    if not (b/'bundle.json').exists(): b.parent.mkdir(exist_ok=True); build(f'/media/ucla/work/ntof_pass1/bundles/pf/{a.arm}_E2_cos',str(b))
    cal=CalibrationBundle.load(str(b)); pin={int(k):float(v) for k,v in cal.t0_abs['x'].items()}
    d=sorted((Path(os.environ['WFT_BEAM_BASE'])/'run_149'/a.sub/'decoded_root').glob('*_01.root'))[0].name; tag='_'.join(d[:-5].split('datrun_')[1].split('_')[:3])
    DG.FEUS.setdefault('D',(1,2)); print(DG.FEUS); ov=DG.Overlay(a.arm,'run_149',a.sub,tag); state=ov.state(); rng=np.random.default_rng(a.seed); print('dead',{p:len(CalibrationBundle.load(str(b)).dead.get(p,[])) for p in 'xy'},'quiet',len(ov.events),'noise med',{p:float(np.median(ov.noise[p])) for p in 'xy'},'t0pin',list(pin.items())[:3],'v_bundle',cal.v_drift,flush=True)
    P=np.load(H.parent/f'charge/out/pool_{a.arm}.npz'); k=(P['x_ncl']==1)&(P['y_ncl']==1)&(P['x_nsig']>=5)&(P['y_nsig']>=5); PX=(199.29-P['x_cen'])[k] if not a.dead else rng.uniform(-150,150,k.sum()); PY=(P['y_cen']-199.29)[k]
    q,yx=QX[a.arm]; sp=1/(1+yx); J=[]
    for i in range(a.n):
        m=rng.integers(len(PX)); u=PX[m]; o=ov.events[i%len(ov.events)]; g=a.gap+a.slant*u; at=a.atten if u<0 or a.atten2 is None else a.atten2
        J.append(dict(eid=i,u=u,v0=PY[m],tu=rng.uniform(-.5,.5),tv=rng.uniform(-.5,.5),ov=o,t0=pin.get(int(o['ftst_x']),-10.)+rng.normal(0,12),adc=a.q*(a.q2 if u>0 else 1)*q/(224*sp),split=sp,v=a.v*(a.gap/g)**a.alpha,gap=g,atten=at,reco=a.reco,dead=a.dead,seed=int(rng.integers(1<<31))))
    with ProcessPoolExecutor(a.jobs,initializer=init,initargs=(str(b),state)) as ex: r=list(ex.map(one,J,chunksize=8))
    z={k:np.array([s[k] for s in r]) for k in ('tu','tv','u','v0','gap','v')}
    for p in 'xy':
        for i,nm in enumerate(('nsig','ncl','rms','smax')): z[f'{p}_{nm}']=np.array([s[p][i] if s[p] else 0 for s in r])
        z[f'{p}_S']=np.array([s[p][4] if s[p] else np.zeros(20) for s in r],np.float32)
    if a.reco:
        for k in r[0]['r']: z['r_'+k]=np.array([s['r'][k] for s in r],float)
    np.savez_compressed(a.out,args=str(vars(a)),**z)
    for p in 'xy': k=(z[p+'_nsig']>=5)&(z[p+'_ncl']==1); print(a.arm,p,'pass',k.mean().round(3),'nsig<5',(z[p+'_nsig']<5).mean().round(3),'ncl>1',(z[p+'_ncl']>1).mean().round(3),'smax',np.median(z[p+'_S'].max(1)),'q',np.median(z[p+'_S'].clip(0).sum(1)),[s.get('err') for s in r if 'err' in s][:1],flush=True)
if __name__=='__main__': main()
