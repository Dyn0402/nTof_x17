"""b2.py -- table and figure: acceptance left by the blocked channels (A, C, D) and D's track share against mask x physics (A/C mean)"""
import numpy as np,pandas as pd,matplotlib.pyplot as plt
E=np.array([5,8,10,12,14,16,18,20,22,24,26,30,40,76]); R={}
for a,f in (('A','b1A_run_145.parquet'),('C','b1C_run_145.parquet'),('D','b1_run_145.parquet'),('D104','b1_run_104.parquet')):
    t=pd.read_parquet(f); f0=t.trk[t.ms>30].mean(); a0=t.acc[t.ms>30].mean(); g=t.groupby(pd.cut(t.ms,E,right=False),observed=True); n=g.size(); o=g.trk.mean(); R[a]=pd.DataFrame(dict(n=n,acc=g.acc.mean()/a0,obs=o/f0,err=np.sqrt(o*(1-o)/n)/f0))
T=pd.DataFrame({f'{a}_{k}':R[a][k] for a in R for k in ('acc','obs','err')}); ph=[]
for a in 'AC': ph.append((R[a].obs/R[a].acc,R[a].err/R[a].acc))
w=[1/e**2 for _,e in ph]; T['phys']=sum(p*q for (p,_),q in zip(ph,w))/sum(w); T['phys_err']=1/np.sqrt(sum(w)); 
for d in ('D','D104'): T[d+'_expect']=T[d+'_acc']*T.phys
T.index=[f'{i.left}-{i.right}' for i in T.index]; T.round(4).to_csv('acceptance_blocked.csv'); print(T.round(3).to_string())
x=np.sqrt(E[:-1]*E[1:]); f,ax=plt.subplots(1,2,figsize=(12,4.2))
for a,c in zip(('A','C','D'),('C0','C2','C3')): ax[0].plot(x,R[a].acc,'o-',color=c,label=f'chamber {a}')
ax[0].set(xlabel='time since flash [ms]',ylabel='share of late tracks that fit on working channels',xscale='log',ylim=(0,1.05)); ax[0].legend()
for d,c,l in (('D','C3','run 145'),('D104','C1','run 104')):
    ax[1].errorbar(x,T[d+'_obs'],T[d+'_err'],fmt='o',color=c,label=f'D, {l}: seen'); ax[1].plot(x,T[d+'_expect'],'-',color=c,label=f'D, {l}: working channels x (A, C trend)')
ax[1].plot(x,T.phys,'--',color='grey',label='A, C corrected for blocked channels'); ax[1].set(xlabel='time since flash [ms]',ylabel='triggers with a track / late value',xscale='log'); ax[1].legend(fontsize=8)
for q in ax: q.set_xticks([5,10,20,40]); q.set_xticklabels(['5','10','20','40'])
f.tight_layout(); f.savefig('fig_blocked_acceptance.png',dpi=110)
