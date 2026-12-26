"""inj.py -- write decoded files of run_145/stat090_0000 tag 000 (FEU 1, 2) with real late D tracks added to early triggers without a D wall signal.
The charge is added on the working channels of the host only.  -> inj/runs/run_145/..., inj/truth.parquet, inj/events.txt"""
import numpy as np,pandas as pd,uproot,awkward as ak,os,shutil,s1,live_cm
from pathlib import Path
from wft import io as wio
from rerun.ntof.ringing.char_all import trigtime
rng=np.random.default_rng(3); run,sub='run_145','stat090_0000'; cfg=s1.cfgof(run,sub); pm=wio.strip_position_map(cfg); T0,T1='260805_14H06_000','260805_14H06_001'
FL=lambda tag,f:[x for x in wio.subrun_files(cfg.BASE_PATH,run,sub,f) if wio.file_tag(x)==tag][0]
t=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic/tracks/cache/trk_D.parquet',filters=[('tag','==',T1),('gated','==',True),('ms','>',30),('wall_D','==',True),('dca_source_mm','<',40)])
t=t[(t.groupby('ev').ev.transform('size')==1)&t.xy_time_ok]; C=pd.read_parquet(f'/media/ucla/work/ntof_pass2/stage2/{run}/{sub}/D/{run}_{sub}_{T1}_D.candidates.parquet')
c=pd.read_parquet(f'/media/dylan/data/x17/sept26_prelim/stage1/candidates_{run}_{sub}.parquet',columns=['eventId','wall_D','is_flash','tag']); ms=trigtime(run,sub).t_pred_ns/1e6
live_cm.install(); R={f:wio.FeuReader(FL(T0,f)) for f in (1,2)}; D={f:wio.FeuReader(FL(T1,f)) for f in (1,2)}
c=c[(c.is_flash==0)&~c.wall_D&c.eventId.isin(R[1].event_ids)&c.eventId.isin(R[2].event_ids)]; c['ms']=c.eventId.map(ms); hosts=[]
for lo,hi in ((12,16),(16,20),(20,22),(22,24),(24,30),(35,75)):
    q=c[(c.ms>=lo)&(c.ms<hi)].eventId.to_numpy(); hosts+=list(rng.choice(q,min(60,len(q)),replace=False))
don=t.ev.unique(); pick=rng.choice(don,len(hosts)); DW={f:{e:W for e,_,W in D[f].iter_events(set(don.tolist()))} for f in (1,2)}
tr=[]; add={1:{},2:{}}
for h,d in zip(hosts,pick):
    r=dict(host=int(h),donor=int(d),ms=float(ms[h])); ok=True
    for f,p in ((1,'x'),(2,'y')):
        k=C[(C.event_id==d)&(C.plane==p)&(C['rank']==0)]
        if not len(k) or d not in DW[f]: ok=False;break
        k=k.iloc[0]; mid=k.p0+k.tan_theta*14; w=np.abs(pm[f]-mid)<=abs(k.tan_theta)*14+4; W=DW[f][d]; S=np.where((W>2*D[f].noise[:,None])&w[:,None],W,0); add[f][int(h)]=S.T.astype(np.float32); r.update({p+'_p0':k.p0,p+'_tan':k.tan_theta,p+'_q':k.q_sum})
    if ok: tr.append(r)
T=pd.DataFrame(tr); o=Path('inj/runs/run_145/stat090_0000'); (o/'decoded_root').mkdir(parents=True,exist_ok=True); (o/'combined_hits_root').mkdir(exist_ok=True)
shutil.copy('/media/ucla/work/ntof_pass1/runs/run_145/run_config.json','inj/runs/run_145/'); 
fr={}
for f in (1,2):
    a=R[f].tree.arrays(['eventId','timestamp','ftst','amplitude']); A=ak.to_numpy(ak.flatten(a.amplitude)).copy(); n=ak.to_numpy(ak.num(a.amplitude)); off=np.r_[0,np.cumsum(n)]; ix={int(e):i for i,e in enumerate(ak.to_numpy(a.eventId))}; fr[f]={}
    for h in T.host:
        i=ix[h]
        if n[i]!=20*512: continue
        x=A[off[i]:off[i+1]].reshape(20,512); W,b=R[f].ref.correct(x); s=add[f][h]*~b[None]; fr[f][h]=float(s.sum()/max(add[f][h].sum(),1)); x[:]=np.clip(x+np.round(s),0,4095).astype(x.dtype)
    with uproot.recreate(o/'decoded_root'/os.path.basename(FL(T0,f)),compression=uproot.LZ4(1)) as g: g.mktree('nt',{'eventId':a.eventId.type.content,'timestamp':a.timestamp.type.content,'ftst':a.ftst.type.content,'amplitude':'var * '+str(A.dtype)}); g['nt'].extend({'eventId':a.eventId,'timestamp':a.timestamp,'ftst':a.ftst,'amplitude':ak.unflatten(A,n)})
T['fx'],T['fy']=T.host.map(fr[1]),T.host.map(fr[2]); T.to_parquet('inj/truth.parquet'); open('inj/events.txt','w').write('\n'.join(map(str,T.host)))
(o/'combined_hits_root'/f'Mx17_{sub}_datrun_{T0}_feu-combined_hits.root').write_bytes(b'')
print(len(T)); print(T.groupby(pd.cut(T.ms,[12,16,20,22,24,30,80]),observed=True)[['fx','fy']].mean())
