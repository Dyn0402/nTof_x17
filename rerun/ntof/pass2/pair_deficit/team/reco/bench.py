"""bench.py -- P(two gated tracks | two leptons each found on its own), REAL donors against DIGITISED donors, same pass-2 chain, same overlay rule.
  bench.py A|C real|digi NPAIR JOBS [scale] [shift_samples]
real: two real single gated tracks (>=25 ms after the flash... T_MIN) of run_145 stat090_0000 tag 000, same ftst; b's waveforms put on b's strips.
digi: steps of two triggered single-lepton events digitised separately on two quiet triggers, then overlaid by the SAME rule."""
import os, sys, json
P='/media/ucla/work/ntof_pass2'; D='/media/dylan/data/x17/ntof_cosmics'
os.environ.update(X17_G4_W_MESH='35.1',X17_W_STRIP='35.1',WORK_DATA='/media/ucla/work',WFT_BEAM_BASE=P+'/overlay_runs/')
R='/home/dylan/PycharmProjects/nTof_x17'; sys.path[:0]=[R,R+'/rerun/ntof']; os.chdir(R)
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from ntof_cosmics.g4_digi import digitise as DG
arm,src,N,J=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); scale=float(sys.argv[5]) if len(sys.argv)>5 else 1.; shift=int(sys.argv[6]) if len(sys.argv)>6 else 0
T_MIN=float(os.environ.get('T_MIN_MS','12')); TAG='260805_14H06_000'; OUT=P+'/pair5/team/reco/out'
MARG=8
def region(W,p,st):
    """strips of the donor's charge: position-ordered span of its >=5 sigma strips around the donor's fitted position, +-MARG"""
    return None
def init(b,state,ms):
    DG.worker_init(b,state,ms)
    import ntof_recipe as NR; NR.install(arm,'pass2')
def tracks(r):
    if not r: return []
    out=[]; by={}
    for pl,tid,p0,tan,g,_ in json.loads(r['tracks_json']): by.setdefault(tid,{})[pl]=(p0,tan,g)
    for t,d in by.items():
        if 'x' in d and 'y' in d and d['x'][2] and d['y'][2] and abs(d['x'][1])<.5 and abs(d['y'][1])<.5: out.append((d['x'][0],d['x'][1],d['y'][0],d['y'][1]))
    return out
def merge(Wa,Wb,ra,rb,pm):
    """b's waveforms replace a's on b's strips, and are added where a has charge too"""
    W={}
    for p in 'xy':
        w=Wa[p].copy(); x=pm[p]; A=(x>ra[p][0])&(x<ra[p][1]); B=(x>rb[p][0])&(x<rb[p][1])
        wb=Wb[p]*scale
        if shift: wb=np.concatenate([np.repeat(wb[:,:1],shift,1),wb[:,:-shift]],1)
        if scale==1.: w[B&~A]=wb[B&~A]; w[B&A]+=wb[B&A]
        else: w[B]+=wb[B]
        W[p]=w
    return W
def span(t,k):   # donor region in one view from its track: p0 at the mesh, tan sign unknown -> +-(27 mm*|tan|) both sides + margin
    h=28*abs(t[k+1])+MARG*.78+2; return (t[k]-h,t[k]+h)
def job(j):
    ft=j['ftst']; rng=np.random.default_rng(j['seed']); pm=DG._ST['pos_maps']
    try:
        if src=='real': Wa,Wb=j['Wa'],j['Wb']
        else:
            Wa=DG.digitise_event(j['sa'],j['ova'],j['t0'],j['adc'],j['xy'],j['v'],rng); Wb=DG.digitise_event(j['sb'],j['ovb'],j['t0'],j['adc'],j['xy'],j['v'],rng)
        ta,tb=tracks(DG.reco_event(1,Wa,ft)),tracks(DG.reco_event(2,Wb,ft))
        o=dict(na=len(ta),nb=len(tb))
        if len(ta)==1 and len(tb)==1:
            a,b=ta[0],tb[0]; W=merge(Wa,Wb,{'x':span(a,0),'y':span(a,2)},{'x':span(b,0),'y':span(b,2)},pm)
            t=tracks(DG.reco_event(3,W,ft))
            near=lambda d:any(abs(q[0]-d[0])<4 and abs(q[2]-d[2])<4 for q in t)
            o.update(n=len(t),fa=near(a),fb=near(b),dx=abs(a[0]-b[0]),dy=abs(a[2]-b[2]),tax=a[1],tay=a[3],tbx=b[1],tby=b[3])
        return o
    except Exception as e: return dict(err=repr(e)[:200])
def main():
    rng=np.random.default_rng(11)
    from ntof_tracking import wft_beam as WB
    ov=DG.Overlay(arm,'run_145','stat090_0000',TAG); st=ov.state(); jobs=[]
    b=f'{P}/g4_sim/bundles/{arm}_sim'
    if src=='real':
        t=pd.read_parquet(P+'/stage3_vt/tracks_run_145_stat090_0000.parquet',columns=['arm','tag','event_id','gated','t_since_flash_ns','x_ftst','y_ftst','x_p0','y_p0'])
        t=t[(t.arm==arm)&(t.tag==TAG)&t.gated.fillna(False).astype(bool)&(t.t_since_flash_ns>T_MIN*1e6)]
        t=t[t.groupby('event_id').event_id.transform('size')==1]
        W={p:{} for p in 'xy'}
        for p in 'xy':
            for e,f,w in ov.rdr[p].iter_events(set(t.event_id.astype(int))): W[p][e]=w
        print('real donors',len(t),flush=True)
        gs=[g for _,g in t.groupby(['x_ftst','y_ftst']) if len(g)>5]; pairs=[]
        for g in gs:
            i=rng.integers(0,len(g),(20000,2)); i=i[i[:,0]!=i[:,1]]; x,y=g.x_p0.to_numpy(),g.y_p0.to_numpy()
            d=np.maximum(abs(x[i[:,0]]-x[i[:,1]]),abs(y[i[:,0]]-y[i[:,1]])); e=g.event_id.to_numpy(int)
            for lo,hi in BINS:
                k=i[(d>=lo)&(d<hi)][:max(1,int(np.ceil(N/len(BINS)/len(gs))))]
                pairs+=[(e[q[0]],e[q[1]],int(g.x_ftst.iloc[0]),int(g.y_ftst.iloc[0])) for q in k]
        for a_,b_,fx,fy in pairs: jobs.append(dict(Wa={p:W[p][a_] for p in 'xy'},Wb={p:W[p][b_] for p in 'xy'},ftst=dict(x=fx,y=fy),seed=1))
    else:
        s=pd.read_parquet(f'{OUT}/singles_{arm}_lep.parquet'); s=s[(s.tan_u.abs()<.5)&(s.tan_v.abs()<.5)]; s=s[s.groupby(['file','eventID']).eventID.transform('size')==1]
        from ntof_cosmics.g4_digi import run_digi as RD
        import re
        log=open(f'{P}/g4_sim/g4_{arm}_ear2_he055e49_pass2.log').read(); adc=float(re.search(r'events, adc/e ([\d.]+)',log).group(1)); v=float(re.search(r'v_true ([\d.]+)',log).group(1)); yx=1.041 if arm=='A' else 1.014
        from pathlib import Path
        from wft.calib import CalibrationBundle
        pin={int(k):float(x) for k,x in CalibrationBundle.load(b).t0_abs['x'].items()}; res=RD.t0_pin_residuals(arm,CalibrationBundle.load(b).t0_abs['x'],Path(P+'/stage3_vt/tracks_run_145_stat090_0000.parquet'))
        S={}
        for f,g in s.groupby('file'):
            q=RD._read_steps(f'{D}/g4_digi/steps_ear2_he055e49/s{f[-3:]}.parquet',{'A':2,'C':3}[arm],{(f,e) for e in g.eventID})
            for e,z in q.groupby('eventID'): S[(f,e)]=z[z.time-z.time.min()<1e6][['u','v','w','edep','time']].reset_index(drop=True)
        ks=list(zip(s.file,s.eventID)); u,vv=s.u_mesh.to_numpy(),s.v_mesh.to_numpy()
        i=rng.integers(0,len(ks),(60000,2)); i=i[i[:,0]!=i[:,1]]; d=np.maximum(abs(u[i[:,0]]-u[i[:,1]]),abs(vv[i[:,0]]-vv[i[:,1]]))
        by={}
        for o in ov.events: by.setdefault((o['ftst_x'],o['ftst_y']),[]).append(o)
        by=[g for g in by.values() if len(g)>3]
        for lo,hi in BINS:
            for q in i[(d>=lo)&(d<hi)][:int(np.ceil(N/len(BINS)))]:
                g=by[rng.integers(len(by))]; k=rng.choice(len(g),2,replace=False); o1,o2=g[k[0]],g[k[1]]
                jobs.append(dict(sa=S[ks[q[0]]],sb=S[ks[q[1]]],ova=o1,ovb=o2,t0=pin[int(o1['ftst_x'])]+float(rng.choice(res)),adc=adc,xy=1/(1+yx),v=v,ftst=dict(x=o1['ftst_x'],y=o1['ftst_y']),seed=int(rng.integers(1<<31))))
    if src=='real': b=f'{P.replace("pass2","pass1")}/bundles/pf/{arm}_E2_beam' if os.path.isdir(f'{P.replace("pass2","pass1")}/bundles/pf/{arm}_E2_beam') else b
    print(len(jobs),'pairs; bundle',b,flush=True)
    import ntof_recipe as NR; NR.install(arm,'pass2')
    with ProcessPoolExecutor(J,initializer=init,initargs=(b,st,3)) as ex: out=pd.DataFrame(ex.map(job,jobs,chunksize=2))
    out.to_parquet(f'{OUT}/bench_{arm}_{src}_s{scale:g}_d{shift}.parquet'); report(out)
BINS=[(0,12),(12,24),(24,40),(40,80),(80,400)]
def report(o):
    if 'err' in o: print('errors',o.err.notna().sum(),o.err.dropna().unique()[:3])
    print('singles alone: P(1)',(o.na==1).mean().round(3),(o.nb==1).mean().round(3),' P(0)',(o.na==0).mean().round(3),(o.nb==0).mean().round(3))
    q=o[o.n.notna()].copy(); q['d']=q[['dx','dy']].max(axis=1)
    for lo,hi in BINS:
        z=q[(q.d>=lo)&(q.d<hi)]; k=(z.n>=2).sum(); m=len(z)
        if m: print(f'  {lo:3d}-{hi:3d} mm n={m:4d}  P(>=2)={k/m:.3f} +- {np.sqrt(max(k/m*(1-k/m),1/m**2)/m):.3f}  both matched {(z.fa&z.fb).mean():.3f}  a {z.fa.mean():.3f} b {z.fb.mean():.3f}')
if __name__=='__main__': main()
