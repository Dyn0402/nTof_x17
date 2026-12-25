import numpy as np,pandas as pd,matplotlib.pyplot as plt,re
nb=259344; e=np.r_[8:24:2.,24:76:4.]; w=np.diff(e); m=(e[1:]+e[:-1])/2; live=52.86*3600
f,ax=plt.subplots(1,3,figsize=(13,4.3),sharey=True); M=pd.read_parquet('cache/thru.parquet'); M=M[M.col]; rows=[]
for a,b in zip('ACD',ax):
    d=pd.read_parquet(f'cache/far_{a}.parquet',columns=['ms','s','cosmic','run',f'wall_{a}']); d=d[d.cosmic|(d.run>=84)]
    for sel,n,col in ((d.s.abs()<30,'points at the capsule (< 30 mm)','k'),(d.s.abs()>60,'misses it by > 60 mm','C1')):
        q=d[sel]; h=np.histogram(q.ms[~q.cosmic],e)[0]; c=q.cosmic.sum()/live*1e-3; r=h/nb/w-c; b.errorbar(m,r,np.sqrt(h)/nb/w,fmt='o',ms=4,color=col,label=n); b.axhline(c,color=col,ls=':',lw=1,label='beam-off level' if col=='C1' else None)
        for x,y,z in zip(m,r,np.sqrt(h)/nb/w): rows.append((a,n,x,y,z))
    if a!='D':
        h=np.histogram(M.ms[~M.cosmic],e)[0]; c=.159*1e-3; b.errorbar(m,h/nb/w-c,np.sqrt(h)/nb/w,fmt='s',ms=4,color='C0',label='A-C through-going')
    t=np.linspace(25,75,50); q=d[(d.s.abs()<30)&~d.cosmic&(d.ms>=36)&(d.ms<40)]; n0=len(q)/nb/4; b.plot(t,n0*np.exp(-(t-38)/29.14),color='.6',label='29.14 ms decay'); b.set_yscale('log'); b.set_title('chamber '+a); b.set_xlabel('time since the flash [ms]')
ax[0].set_ylabel('tracks per bunch and ms'); ax[0].legend(fontsize=7); f.tight_layout(); f.savefig('fig_origin_time.png',dpi=110); pd.DataFrame(rows,columns=['arm','class','ms','rate','err']).to_csv('origin_time.csv',index=False)
r=pd.read_csv('t1_rank.csv'); f,ax=plt.subplots(1,2,figsize=(11,5.4))
for a,b in zip('AC',ax):
    q=r[r.arm==a].sort_values('ks').tail(18); y=np.arange(len(q)); b.barh(y,q.ks,color='C0',alpha=.6,label='data vs digitised 12B'); b.plot(q.ks_run_max,y,'k|',ms=12,label='largest run-to-run distance in data'); b.axvline(q.ks_stat95.iloc[0],color='C1',label='95 % statistical limit'); b.set_yticks(y,q.q,fontsize=8); b.set_xlabel('Kolmogorov-Smirnov distance'); b.set_title('chamber '+a); b.legend(fontsize=8,loc='lower right')
f.tight_layout(); f.savefig('fig_rank.png',dpi=110)
for a in 'ACD':
    d=pd.read_parquet(f'cache/far_{a}.parquet'); d=d[~d.cosmic&(d.ms>=26)]; k=d['wall_'+a].astype(bool); print(a,'far share all %.4f, with wall %.4f; near kept %.4f'%((d.s.abs()>60).mean(),(d[k].s.abs()>60).mean(),k[d.s.abs()<30].mean()))
d=pd.read_parquet('cache/trk_D.parquet',columns=['ms','cosmic','x_local','y_local','q_total','wall_D','x_n_sig5','y_n_sig5','amp_norm','chi2dof_y','x_cens_frac'],filters=[('gated','==',True),('ms','>=',12),('cosmic','==',False)]); f=pd.read_parquet('cache/far_D.parquet',columns=['s'])
