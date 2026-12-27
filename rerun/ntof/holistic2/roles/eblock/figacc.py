"""figacc.py -- fig_acceptance.png: final share of tracks on working channels against time, with eeff's crossing electrons; fig_runs.png: scale of the recovery time per run"""
import pandas as pd,numpy as np,matplotlib.pyplot as plt
O=pd.read_csv('acc_blocked_all.csv'); old=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/pass2/r5/cal/acc_blocked.csv'); X=pd.read_csv('/media/dylan/data/x17/holistic2/eblock/rerun/eeff_new/final_eff.csv'); f,ax=plt.subplots(1,3,figsize=(16,4.7),sharey=True)
for i,a in enumerate('ACD'):
    for c,col,n in (('ded','#b5402a','dedicated, 8.4e12 protons'),('par','#2a6fb5','parasitic, 4.1e12')):
        q=O[(O.arm==a)&(O.cls==c)].sort_values('ms'); ax[i].errorbar(q.ms,q.acc,q.err,xerr=(q.hi-q.lo)/2,fmt='o',ms=4,color=col,label=n); z=old[(old.arm==a)&(old.cls==c)].sort_values('ms'); ax[i].plot(z.ms,z.acc,':',color=col,lw=1.2,label='run 145 only (old table)' if c=='ded' else None)
        if a!='D' and c=='par': e=X[(X.arm==a)&(X.lo<12)]; ax[i].errorbar(e.lo+.5,e.cross_par,e.e_cross_par,fmt='s',ms=5,mfc='w',color='#2a6fb5',label='parasitic, efficiency from crossing electrons (eeff)')
    ax[i].set(title=f'chamber {a}',xlabel='time after the flash [ms]',xlim=(0,30) if a=='D' else (0,14),ylim=(-.02,1.25)); ax[i].grid(alpha=.3)
ax[0].set_ylabel('share of tracks on working strips'); ax[0].legend(fontsize=7.5,loc='upper left'); f.tight_layout(); f.savefig('fig_acceptance.png',dpi=110)
R=pd.read_csv('run_scale.csv'); f,ax=plt.subplots(figsize=(9.5,4.6))
for a,col,m in (('A','#b5402a','o'),('C','#2a6fb5','s'),('D','#3a8a4a','^')): q=R[(R.arm==a)&(R.cls=='ded')]; ax.errorbar(q.run,np.exp(q.lns),np.exp(q.lns)*q.sd,fmt=m,ms=4.5,color=col,label=f'chamber {a}, dedicated')
ax.axhline(1,color='.6',lw=.8); ax.set(xlabel='run',ylabel='recovery time relative to the campaign median'); ax.grid(alpha=.3); ax.legend(fontsize=9); f.tight_layout(); f.savefig('fig_runs.png',dpi=110)
s=R[R.cls=='ded'].pivot(index='run',columns='arm',values='lns'); print('run-to-run rms',s.std().round(3).to_dict(),'min/max',np.exp(s.min()).round(2).to_dict(),np.exp(s.max()).round(2).to_dict(),'corr A-C',round(s.A.corr(s.C),2),'A-D',round(s.A.corr(s.D),2))
