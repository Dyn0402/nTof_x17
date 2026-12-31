"""event displays: waveforms (strip x sample) with free line and capsule line"""
import sys,pickle; import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=pd.concat([pd.read_parquet(f) for f in __import__('glob').glob('rf_[0-9]*.parquet')]).set_index('ix'); E=pd.read_parquet('ev2.parquet'); ids=[int(x) for x in sys.argv[2:]]; n=len(ids); T=pd.read_parquet('tmap.parquet')
f,ax=plt.subplots(n,2,figsize=(11,2.6*n),squeeze=False)
for i,k in enumerate(ids):
    e=E.loc[k]; r=R.loc[k]; P=pickle.load(open(f'pl/{e.run}_{e.tag}_{e.arm}.pkl','rb')); pay={p[0]:p for p in P['pay']}[e.event_id]
    for j,(p,t,c) in enumerate((('x','tl','cl'),('y','th','ch'))):
        a=ax[i,j]; W=pay[1].get(p) or []; 
        if not np.isfinite(r.get(p+'_w',np.nan)): continue
        u=min(W,key=lambda u:abs(np.median(u['pos'])-getattr(e,p+'_p0')-r[p+'_w']*400)); o=np.argsort(u['pos']); X=u['pos'][o]; w=u['W'][o]; vm=np.percentile(w,99.5)
        a.imshow(w,aspect='auto',origin='lower',extent=[-30,w.shape[1]*60-30,X[0]-.39,X[-1]+.39],cmap='Greys',vmin=0,vmax=vm); tt=np.array([0,1000]); a.plot(tt+r[p+'_t0']+100,r[f'{p}_p0'] if 0 else getattr(e,p+'_p0')+r[p+'_w']*tt,'r-',lw=1.2); w2=r[p+'_w']+(e[c]-e[t])/T.loc[(e.arm,p),'a']; a.plot(tt+r[p+'_t0_ch']+100,r[p+'_p0_ch']+w2*tt,'b--',lw=1.2); a.set_ylim(X[0]-1,X[-1]+1)
        a.set_title(f"{k} {e.kind} {e.arm}{p} r={e[t]-e[c]:.2f} chi2/dof {r[p+'_chi']/r[p+'_dof']:.1f} D={((r[p+'_chi_ch']-r[p+'_chi'])/max(1,r[p+'_chi']/r[p+'_dof'])):.0f}",fontsize=7)
plt.tight_layout(); plt.savefig(sys.argv[1],dpi=70)
