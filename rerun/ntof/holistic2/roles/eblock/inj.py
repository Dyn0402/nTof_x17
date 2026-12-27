"""inj.py ARM [T0 T1] -- decoded files of one acquisition with real late tracks of the next one added to triggers without own wall (after dwave/inj.py).
Charge is added on channels that work (AC state of live_cm) only.  Bins below 14 ms, dedicated and parasitic apart, and 35-60 ms as control."""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/eblock/code')
import numpy as np,pandas as pd,uproot,awkward as ak,os,shutil,glob
from pathlib import Path
from rerun.ntof.ringing import live_cm as L
from wft import io as wio
from donors import posmap,FE,late
L.AC=True; arm=sys.argv[1]; run,sub='run_145','stat090_0000'; T0,T1='260805_14H06_003','260805_14H06_004'; B='/media/ucla/work/ntof_pass1/runs/'; rng=np.random.default_rng(3); pm=posmap(arm); F=dict(zip('xy',FE[arm]))
FL=lambda tag,f:glob.glob(f'{B}{run}/{sub}/decoded_root/*_{tag}_{f:02d}.root')[0]
t=late(run,sub,arm); t=t[(t.tag==T1)&(t.tanx.abs()<.5)&(t.tany.abs()<.5)]; t=t[t.groupby('event_id').event_id.transform('size')==1]
c=pd.read_parquet(f'/media/ucla/work/ntof_pass2/triggers/triggers_{run}_{sub}.parquet',columns=['tag','event_id','intensity_e10','has_beam','in_bunch','is_flash','t_since_flash_ns','wall_'+arm]); c=c[(c.tag==T0)&c.has_beam&c.in_bunch&~c.is_flash&~c['wall_'+arm].fillna(False)].drop_duplicates('event_id'); c['ms']=c.t_since_flash_ns/1e6; c['ded']=c.intensity_e10>=600
def Rd(tag,f):
    r=wio.FeuReader(FL(tag,f)); a=r.tree.arrays(['amplitude'],entry_stop=1500,library='np')['amplitude']; r.R=L.Ref(np.stack([x.reshape(-1,512) for x in a if len(x)==r.n_sample*512]).astype(np.float32)); return r
R={p:Rd(T0,f) for p,f in F.items()}; D={p:Rd(T1,f) for p,f in F.items()}; H=[]
for lo,hi in ((1,1.5),(1.5,2.5),(2.5,3.5),(3.5,5),(5,7),(7,10),(10,14),(35,60)):
    for d in (True,False): q=c[(c.ms>=lo)&(c.ms<hi)&(c.ded==d)&c.event_id.isin(R['x'].event_ids)&c.event_id.isin(R['y'].event_ids)]; H.append(q.sample(min(len(q),45),random_state=1))
H=pd.concat(H); pick=t.sample(len(H),replace=True,random_state=2); DW={p:{e:D[p].R.correct(raw.T)[0] for e,_,W,raw in D[p].iter_events(set(pick.event_id),with_raw=True)} for p in 'xy'}; tr=[]; add={'x':{},'y':{}}
for h,d in zip(H.itertuples(),pick.itertuples()):
    r=dict(host=int(h.event_id),donor=int(d.event_id),ms=h.ms,ded=h.ded)
    if any(d.event_id not in DW[p] for p in 'xy'): continue
    for p in 'xy':
        p0=getattr(d,p+'_p0'); tn=getattr(d,p+'_tan_theta'); W=DW[p][d.event_id]; w=np.abs(pm[p]-(p0+14*tn))<=abs(tn)*14+4; add[p][r['host']]=np.where((W>2*D[p].R.noise)&w[None],W,0).astype(np.float32); r.update({p+'_p0':p0,p+'_tan':tn,p+'_q':getattr(d,p+'_q_sum')})
    tr.append(r)
T=pd.DataFrame(tr); o=Path(f'inj/runs/{run}/{sub}'); (o/'decoded_root').mkdir(parents=True,exist_ok=True); (o/'combined_hits_root').mkdir(exist_ok=True); shutil.copy(f'{B}{run}/run_config.json',f'inj/runs/{run}/')
for p,f in F.items():
    a=R[p].tree.arrays(['eventId','timestamp','ftst','amplitude']); A=ak.to_numpy(ak.flatten(a.amplitude)).copy(); n=ak.to_numpy(ak.num(a.amplitude)); off=np.r_[0,np.cumsum(n)]; ix={int(e):i for i,e in enumerate(ak.to_numpy(a.eventId))}; fr={}
    for h in T.host:
        i=ix[h]
        if n[i]!=20*512: continue
        x=A[off[i]:off[i+1]].reshape(20,512); b=R[p].R.correct(x)[1]; s=add[p][h]*~b[None]; fr[h]=float(s.sum()/max(add[p][h].sum(),1)); x[:]=np.clip(x+np.round(s),0,4095).astype(x.dtype)
    with uproot.recreate(o/'decoded_root'/os.path.basename(FL(T0,f)),compression=uproot.LZ4(1)) as g: g.mktree('nt',{'eventId':a.eventId.type.content,'timestamp':a.timestamp.type.content,'ftst':a.ftst.type.content,'amplitude':'var * '+str(A.dtype)}); g['nt'].extend({'eventId':a.eventId,'timestamp':a.timestamp,'ftst':a.ftst,'amplitude':ak.unflatten(A,n)})
    T['f'+p]=T.host.map(fr)
T.to_parquet(f'inj/truth_{arm}.parquet'); open(f'inj/events_{arm}.txt','w').write('\n'.join(map(str,T.host)))
(o/'combined_hits_root'/f'Mx17_{sub}_datrun_{T0}_feu-combined_hits.root').write_bytes(b''); print(arm,len(T),T.groupby([pd.cut(T.ms,[1,1.5,2.5,3.5,5,7,10,14,80]),'ded'],observed=True)[['fx','fy']].mean().round(2).unstack().to_string())
