"""figjudge.py -- fig_judge.png from judge_ac.csv; fig_perpendicular.png from pileup2.csv"""
import pandas as pd,numpy as np,matplotlib.pyplot as plt
R=pd.read_csv('judge_ac.csv'); R=R[(R.half=='all')&(R['mode']=='ac')]; f,ax=plt.subplots(1,2,figsize=(12.5,4.6)); B=[(1,4),(4,8),(8,14)]
for i,a in enumerate('AC'):
    for c,col,d in (('ded','#b5402a',-.08),('par','#2a6fb5',.08)):
        X=[];
        for j,(lo,hi) in enumerate(B):
            z=R[(R.arm==a)&(R.cls==c)&(R.lo>=lo)&(R.lo<hi)]; n=z.pt_p2.sum(); X.append((j+d,z.pt_new.sum()/n,np.sqrt(z.gained.sum()+z.lost.sum())/n,z.nowall_new.sum()/z.nowall_p2.sum(),z.nowall_new.sum()/z.nowall_p2.sum()*np.sqrt(1/z.nowall_new.sum()+1/z.nowall_p2.sum())))
        X=np.array(X); n={'ded':'dedicated','par':'parasitic'}[c]; ax[i].errorbar(X[:,0],X[:,1],X[:,2],fmt='o',color=col,label=n+', pointing with wall signal'); ax[i].errorbar(X[:,0]+.05,X[:,3],X[:,4],fmt='s',mfc='w',color=col,label=n+', without wall signal')
    ax[i].axhline(1,color='.5',lw=.8); ax[i].set(title=f'chamber {a}',xticks=[0,1,2],xticklabels=['1-4','4-8','8-14'],xlabel='time after the flash [ms]',ylim=(0,3.6)); ax[i].grid(alpha=.3)
ax[0].set_ylabel('tracks, live_cm_ac / pass 2'); ax[1].legend(fontsize=8); f.tight_layout(); f.savefig('fig_judge.png',dpi=110)
f,ax=plt.subplots(1,2,figsize=(12.5,4.4),sharey=True)
for x,fn,t in zip(ax,('pileup2.csv','pileup2_C.csv'),('chamber A, 4.5-6 ms','chamber C, 3.5-5 ms')):
    d=pd.read_csv(fn); d['x']=[np.mean([float(v) for v in s.strip('(]').split(',')]) for s in d.x_local]
    for k,col,m in (('|tanx|<.04','#b5402a','o'),('|tanx|>.08','#2a6fb5','s')): q=d[d.flat==k]; x.errorbar(q.x,q['ded/par'],q.err,fmt=m,color=col,label={'|tanx|<.04':'perpendicular, |tan x| < 0.04','|tanx|>.08':'inclined, |tan x| > 0.08'}[k])
    x.set(title=t,xlabel='track position x [mm]'); x.grid(alpha=.3)
ax[0].set_ylabel('tracks, dedicated / parasitic'); ax[0].legend(fontsize=9); f.tight_layout(); f.savefig('fig_perpendicular.png',dpi=110)
