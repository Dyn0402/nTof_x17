#!/usr/bin/env python3
"""digi_reco.py -- Geant4 (or synthetic) ionisation in chamber A on the bench -> waveforms -> the production wft reconstruction.
  digi_reco.py calib                      ADC per electron from the muon control, matched to the charge of Run 1
  digi_reco.py run TAG [N] [variant]      TAG = muon_4000_0, electron_3_12, ..., toy_0 / toy_12 (straight Fischle clusters)
Signal per electron: transverse diffusion Dp (bundle), longitudinal diffusion 0.25 mm/sqrt(cm), v 35.8 um/ns, Gamma gain (shape 1.5), landing with the
bundle's footprint (0.30 mm, deterministic), RC spreading on Y, X template, 60 ns samples; added to the raw ADC of real quiet triggers of Run 1 (sat_det3),
12-bit rail, pedestal and common-mode subtraction, 5 sigma hits, wft.seed, wft.reco._worker_fit (all production settings).
Every species uses the same overlay, position and clock phase for the same event index."""
import os, sys, json
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
R='/home/dylan/PycharmProjects/nTof_x17'; W='/media/ucla/work/claude-jobs/08e670c7/electrons_reco'; sys.path[:0]=[R,R+'/mx_june_cosmic_qa']; os.chdir(R); sys.dont_write_bytecode=True
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
SRC='/media/ucla/work/claude-jobs/d006ab29/pass1_all/mx17_det3_saturday_scan_6-27-26/long_run_resist_490V_drift_1000V/mx17_3/calib_bundle'; B=W+'/out/bundle_ideal'
JOBS=11; DL=0.25; POLYA=1.5; Q50=10190.; XY=0.943          # median x charge and x/y of clean Run 1 tracks
VAR={'nom':{}, 'mis':dict(sig=1.25,rc=1.5,dp=1.15,tj=25.), 'q50':dict(q=.5)}   # 'mis': generated with another chamber response than the fit assumes
_S={}
def overlays():
    import qa_config as qc, uproot, glob
    from wft import io as wio
    f=W+'/out/overlays.pkl'; c=qc.RUNS['sat_det3']
    if not os.path.exists(f):
        import pickle; ev=[]; st=[]
        for i,(a,b) in enumerate(zip(wio.subrun_files(c.BASE_PATH,c.RUN,c.SUB_RUN,7),wio.subrun_files(c.BASE_PATH,c.RUN,c.SUB_RUN,8))):
            h=uproot.open(glob.glob(c.combined_hits_dir+f'*_{wio.file_tag(a)}_feu-combined_hits.root')[0])['hits'].arrays(['eventId','feu','channel','amplitude','significance'],library='pd')
            h=h[h.feu.isin((7,8))]; n=h.groupby(['eventId','feu']).size().unstack(fill_value=0); rd={'x':wio.FeuReader(a),'y':wio.FeuReader(b)}; hs={}
            for p,fe in (('x',7),('y',8)):
                s=h[(h.feu==fe)&(h.significance>0)]; s=(s.amplitude/s.significance).groupby(s.channel).median(); z=np.maximum(rd[p].noise,3.).astype(float); z[s.index.to_numpy(int)]=s.to_numpy(); hs[p]=z
            bad=set(n[(n[7]>4)|(n[8]>4)].index); ids=sorted((set(rd['x'].event_ids.tolist())&set(rd['y'].event_ids.tolist()))-bad); raw={}
            for p in 'xy':
                for e,ft,w,r in rd[p].iter_events(set(ids),with_raw=True): raw.setdefault(e,{})[p]=(ft,r.T.astype(np.float32))
            st.append(dict(ped={p:rd[p].ped for p in 'xy'},noise={p:rd[p].noise for p in 'xy'},hs=hs,ns=rd['x'].n_sample))
            ev+=[dict(f=i,x=q['x'][1],y=q['y'][1],fx=q['x'][0],fy=q['y'][0]) for q in raw.values() if len(q)==2]
        pickle.dump((ev,st,{p:wio.strip_position_map(c)[fe] for p,fe in (('x',7),('y',8))}),open(f,'wb'))
    import pickle; return pickle.load(open(f,'rb'))
def init(tag,var,adc):
    from ntof_cosmics.g4_digi import digitise as DG
    from wft import reco as wr, model as wm
    ev,st,pm=overlays(); wr._worker_init(B); wm.set_nsamp(st[0]['ns']); DG.RC_POINT_SIGMA=.30*VAR[var].get('sig',1.)
    _S.update(ev=ev,st=st,pm=pm,adc=adc*VAR[var].get('q',1.),var=VAR[var],tag=tag)
    if tag.startswith('toy'): return
    s=pd.read_parquet(f'{W}/steps/{tag}_steps.parquet'); t=pd.read_parquet(f'{W}/steps/{tag}_ev.parquet'); s=s.sort_values('ev',kind='stable'); _S.update(s=s,k=s.ev.to_numpy(),t=t)
def wls(d,x,n):
    d,x,n=map(np.asarray,(d,x,n)); m=np.average(d,weights=n); return float((n*(d-m)*x).sum()/max((n*(d-m)**2).sum(),1e-9))
def one(i):
    from ntof_cosmics.g4_digi import digitise as DG
    from wft import io as wio, model as wm, reco as wr, seed as ws
    g=np.random.default_rng([31,i]); o=_S['ev'][g.integers(len(_S['ev']))]; st=_S['st'][o['f']]; c={'x':g.uniform(60,340),'y':g.uniform(60,340)}; jit=g.uniform(-5,5)+g.normal()*_S['var'].get('tj',0.)
    rng=np.random.default_rng([77,i]); tag=_S['tag']; tr={}
    if tag.startswith('toy'):
        sys.path.insert(0,R+'/rerun/model_audit/ws_floor'); import floor_toy as FT
        tn=np.tan(np.radians(float(tag.split('_')[1]))); d,x=FT.electrons(tn*2**.5 if 0 else tn,dict(G=29.99,landau=True,delta_range=True),rng); y=tn*d
        n=np.ones(len(d),int); P=dict(x=x,y=y); tr={f'{k}_{p}':tn for k in('ent','lin') for p in 'xy'}; tr.update(rms_x=0.,rms_y=0.,ke=0.,stops=False,ev=i); prim=np.ones(len(d),bool)
    else:
        T=_S['t']
        if i>=len(T): return None
        t=T.iloc[i]; a,b=np.searchsorted(_S['k'],[t.ev,t.ev+1]); s=_S['s'].iloc[a:b]; d=s.d.to_numpy(float); n=s.n.to_numpy(); prim=s.prim.to_numpy()
        P={p:s[p].to_numpy(float)-t['mesh_'+p] for p in 'xy'}; tr={k:t[k] for k in ('ev','ke','stops','back','ent_x','ent_y','lin_x','lin_y','exi_x','exi_y','rms_x','rms_y')}   # line crosses the mesh at 0
    tr['ne'],tr['nd']=int(n.sum()),int(n[~prim].sum())
    for p in 'xy': tr['ion_'+p]=wls(d,P[p],n) if len(d)>2 else np.nan; tr['c_'+p]=c[p]
    H=dict(wm.HYPER); H['rc_D_y']*=_S['var'].get('rc',1.); v=wm.CAL.v_drift*1e-3; dd=np.repeat(d,n); ta=(dd+rng.normal(size=len(dd))*DL*np.sqrt(dd/10))/v; gain=rng.gamma(POLYA,1/POLYA,len(dd)); u=dd/v
    pin=wr._CAL.t0_abs; t0=dict(x=pin['x'][o['fx']]+jit,y=pin['y'][o['fy']]+jit); Ws={}; hits=[]
    for p,fe in (('x',7),('y',8)):
        xx=c[p]+np.repeat(P[p],n)+rng.normal(size=len(dd))*H['Dp']*_S['var'].get('dp',1.)*np.sqrt(u)
        sg=DG.plane_waveform_rc(p,xx,ta,gain*_S['adc']*(1. if p=='x' else 1/XY),_S['pm'][p],t0[p],H)*wm.GAIN[p][:,None]
        w=np.clip(o[p]+sg.T,0,4095.); Ws[p]=DG._cns(w-st['ped'][p][None]).T; hits.append(DG.emulate_hits(Ws[p],st['hs'][p],fe,0))
    H_=pd.concat(hits); cal=wr._CAL; dead=(cal.dead or {}) if ws.DEAD_SEED else {}; pm={7:_S['pm']['x'],8:_S['pm']['y']}; ft=dict(x=o['fx'],y=o['fy'])
    sd=ws.seeds_from_hits(H_,pm,7,8,hot=cal.hot,dead=dead).get(0); r={}
    if sd is not None and not sd['spark'] and (sd['x'] or sd['y']):
        wi,us={},{}
        for p in 'xy':
            for s_ in sd[p]:
                q=wio.extract_window(Ws[p],st['noise'][p],_S['pm'][p],s_.channels,3,dead=dead.get(p))
                if q is not None: wi.setdefault(p,[]).append(dict(W=q.W,pos=q.pos,noise=q.noise,ch=q.ch)); us.setdefault(p,[]).append(s_)
            if not sd[p]: wi['_rescue_'+p]=dict(W=Ws[p],noise=st['noise'][p],pos=_S['pm'][p])
        if any(k in wi for k in 'xy'): r=wr._worker_fit((i,wi,us,sd['n_hits'],False,ft)); [r.pop(k,None) for k in('_cand','_splits','_ladder')]
    r.update(tr,i=i,spark=bool(sd and sd['spark'])); return r
def run(tag,N,var,adc,jobs=JOBS):
    with ProcessPoolExecutor(jobs,initializer=init,initargs=(tag,var,adc)) as ex: return pd.DataFrame([r for r in ex.map(one,range(N),chunksize=8) if r])
def main():
    if not os.path.exists(B+'/bundle.json'):
        from ntof_cosmics.g4_digi.sim_bundle import build; build(SRC,B)
    print('overlay events',len(overlays()[0]),flush=True); f=W+'/out/adc.json'
    if sys.argv[1]=='calib':
        a=25.
        for k in range(3):
            r=pd.concat([run(t,330,'nom',a) for t in('muon_4000_0','muon_4000_12')]); print(a,r.x_q_sum.median(),(r.x_q_sum/r.y_q_sum).median(),flush=True); a*=Q50/r.x_q_sum.median()
        json.dump(a,open(f,'w')); return
    import time; t=time.time(); tag=sys.argv[2]; N=int(sys.argv[3]) if len(sys.argv)>3 else 1500; var=sys.argv[4] if len(sys.argv)>4 else 'nom'
    r=run(tag,N,var,json.load(open(f))); r.to_parquet(f'{W}/out/{tag}_{var}.parquet',index=False); g=lambda v:np.degrees(np.percentile(abs(v-v.median()),68))
    ok=r.x_ok.fillna(False).astype(bool); q=r[ok]; print(tag,var,len(r),'ok %.3f'%ok.mean(),'s68 x vs line %.3f entry %.3f; y %.3f'%(g(q.x_tan_theta-q.lin_x),g(q.x_tan_theta-q.ent_x),g((r.y_tan_theta-r.lin_y).dropna())),'med shift %.3f'%np.degrees((q.x_tan_theta-q.lin_x).median()),'chi2/dof %.2f'%(q.x_chi2/q.x_dof).median(),'q %.0f sat %.2f'%(q.x_q_sum.median(),(q.x_n_sat_strips>0).mean()),'%.0f s'%(time.time()-t),flush=True)
if __name__=='__main__': main()
