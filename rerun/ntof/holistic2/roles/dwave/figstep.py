"""figstep.py -- fig_step30.png, step_final.csv: the merged table stage3_r5 (live_cm at 18-30 ms, pass 2 elsewhere) against r4, chamber D, 20 acquisitions, gated, < 40 mm from the source axis"""
import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=['run_104_stat090_0003','run_145_stat090_0000','run_145_stat090_0001']; o=pd.concat(pd.read_parquet(f'/media/ucla/work/ntof_pass2/stage3_r4/tracks_{s}.parquet') for s in S); w=pd.concat(pd.read_parquet(f'merge/r5_rule/tracks_{s}.parquet') for s in S); tl=set(w[w.live_src==1].tag); rng=np.random.default_rng(1)
g=lambda d,a:d[(d.arm.astype(str)==a)&d.gated.astype(bool)&(d.dca_source_mm<40)&d.tag.isin(tl)].assign(ms=lambda t:t.t_since_flash_ns/1e6); E=[18,20,22,24,26,28,30,32,34,38,44,52,76]; R=[]
A=g(w,'A'); T={'pass 2 (r4)':g(o,'D'),'merged (r5)':g(w,'D')}
for n,d in T.items():
    for lo,hi in zip(E[:-1],E[1:]):
        q=d[(d.ms>=lo)&(d.ms<hi)]; a=((A.ms>=lo)&(A.ms<hi)).sum(); k=len(q); wa=q.wall_D.fillna(False).astype(float); lq=q.q_rel.dropna().to_numpy(); al=d.acc_blocked[(d.ms>=lo)&(d.ms<hi)].mean() if 'acc_blocked' in d else np.nan
        r=k/a; R.append(dict(table=n,lo=lo,hi=hi,n=k,DA=r,DA_err=r*np.sqrt(1/k+1/a),acc=al,DA_corr=(1/q.acc_blocked).sum()/a if 'acc_blocked' in q and lo>=18 else np.nan,no_wall=1-wa.mean(),q_rel=np.median(lq),q_err=np.std([np.median(rng.choice(lq,len(lq))) for _ in range(200)]),q_total=q.q_total.median(),tan=q.tany.abs().median()))
R=pd.DataFrame(R); R['DA_corr_err']=R.DA_err*R.DA_corr/R.DA; R.to_csv('step_final.csv',index=False); print(R.round(3).to_string(index=False))
f,ax=plt.subplots(1,2,figsize=(10,4))
for (n,r),c in zip(R.groupby('table',sort=False),('0.55','tab:blue')):
    x=(r.lo+r.hi)/2; k=dict(xerr=(r.hi-r.lo)/2,fmt='o',ms=4,color=c,label=n); ax[0].errorbar(x,r.DA,r.DA_err,**k); ax[1].errorbar(x,r.q_rel,r.q_err,**k)
r=R[R.table=='merged (r5)']; ax[0].errorbar((r.lo+r.hi)/2,r.DA_corr,r.DA_corr_err,fmt='s',mfc='w',ms=4,color='tab:red',label='merged / acceptance of the blocked channels')
for a in ax: a.axvspan(18,30,color='tab:blue',alpha=.08); a.set_xlabel('time since the flash [ms]'); a.legend(frameon=False,fontsize=8)
ax[0].set_ylabel('tracks from the capsule, D / A'); ax[0].set_ylim(0,1.3); ax[1].set_ylabel('median corrected charge q_rel'); ax[1].set_ylim(.8,1.2); plt.tight_layout(); plt.savefig('fig_step30.png',dpi=130)
