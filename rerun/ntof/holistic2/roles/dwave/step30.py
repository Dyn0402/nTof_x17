"""step30.py -- merge check, and the step at 30 ms: live_cm against pass 2 for D, same acquisitions, same calibrations"""
import pandas as pd,numpy as np
import warnings; warnings.filterwarnings("ignore")
S=['run_104_stat090_0003','run_145_stat090_0000','run_145_stat090_0001','run_145_stat090_0002']; K=['tag','event_id','arm','track_id']; A,B=[],[]
for s in S:
    a=pd.read_parquet(f'/media/ucla/work/ntof_pass2/stage3_r4/tracks_{s}.parquet'); w=pd.read_parquet(f'merge/r5_full/tracks_{s}.parquet'); f=pd.read_parquet(f'merge/full18/tracks_{s}.parquet')
    o=w[w.live_src==0].reset_index(drop=True); ms=a.t_since_flash_ns/1e6; tl=set(w[w.live_src==1].tag.astype(str)); q=a[~((a.arm.astype(str)=='D')&(ms>=18)&(ms<30)&a.tag.astype(str).isin(tl))]
    c=[c for c in a.columns if c not in('gated','d_early')]; x=q.set_index(K)[[k for k in c if k not in K]].sort_index(); y=o.set_index(K)[[k for k in c if k not in K]].sort_index(); y0=q.set_index(K).sort_index(); y1=o.set_index(K).sort_index()
    m=y0.reset_index().arm.astype(str)!='D'; print(s,'rows outside the window unchanged:',x.equals(y),len(x),'| gated of A,B,C unchanged:',(y0.gated.to_numpy()[m]==y1.gated.to_numpy()[m]).all(),'| D pass-2 rows < 18 ms taken out of gated by the shape cut',int((y1.gated_r4&~y1.gated).sum()))
    # window tables = full tables inside the window
    u=w[w.live_src==1].set_index(K).sort_index(); v=f[(f.live_src==1)&(f.t_since_flash_ns<30e6)].set_index(K).sort_index(); print('   window merge equals 18-76 ms merge inside the window:',u.equals(v),len(u))
    a=a[a.tag.astype(str).isin(tl)]; f=f[f.tag.astype(str).isin(tl)]; A.append(a); B.append(f)
A,B=pd.concat(A,ignore_index=True),pd.concat(B,ignore_index=True)
def sel(d,arm,new=False):
    m=(d.arm.astype(str)==arm)&d.gated.astype(bool)&(d.dca_source_mm<40)&~d.is_flash.fillna(0).astype(bool); return d[m].assign(ms=d.t_since_flash_ns/1e6)
P,L,R=sel(A,'D'),sel(B,'D'),sel(A,'A'); rng=np.random.default_rng(2); pairs=['run','tag','event_id']
for T in (P,L,R): T['par']=T.tag.str[-1].astype(int)%2
print('\npointing gated D tracks (dca < 40 mm); err = binomial on the not-common tracks'); O=[]
for lo,hi in ((22,24),(24,26),(26,28),(28,30),(30,32),(32,36),(36,46),(46,76)):
    p,l,r=(T[(T.ms>=lo)&(T.ms<hi)] for T in (P,L,R)); kp=set(map(tuple,p[pairs].astype(str).values)); kl=set(map(tuple,l[pairs].astype(str).values)); a,b=len(kl-kp),len(kp-kl)
    j=p.drop_duplicates(pairs).merge(l.drop_duplicates(pairs),on=pairs,suffixes=('','_l')); j=j[(abs(j.x_local-j.x_local_l)<3)&(abs(j.y_local-j.y_local_l)<3)]; g=lambda v:(np.median(v),1.253*np.std(v)/np.sqrt(len(v)) if 0 else np.std([np.median(rng.choice(v,len(v))) for _ in range(200)]))
    q=g((j.q_total_l/j.q_total).to_numpy()); tx=g((j.tanx_l-j.tanx).abs().to_numpy()); bx=(j.tanx_l-j.tanx); by=(j.tany_l-j.tany); c=lambda v:(v.clip(-.05,.05).mean(),v.clip(-.05,.05).std()/np.sqrt(len(v)))
    O.append(dict(ms=f'{lo}-{hi}',pass2=len(p),live=len(l),ratio=len(l)/len(p),err=np.sqrt(a+b)/len(p),D_A_pass2=len(p)/len(r),D_A_live=len(l)/len(r),errDA=len(l)/len(r)*np.sqrt(1/len(l)+1/len(r)),q=q[0],qerr=q[1],dtx=c(bx)[0],dtx_e=c(bx)[1],dty=c(by)[0],dty_e=c(by)[1],wall_p=p.wall_D.mean(),wall_l=l.wall_D.mean(),qrel_p=p.q_rel.median(),qrel_l=l.q_rel.median()))
O=pd.DataFrame(O); O.to_csv('step30.csv',index=False); print(O.round(4).to_string(index=False))
