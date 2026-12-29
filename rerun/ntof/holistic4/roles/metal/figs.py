"""figs.py -- fig_time_targets.png, fig_size.png, fig_perkg.png and periods.csv from final.csv, final_time.csv, perkg.csv, inv_*.csv"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False}); P=['none','B4C','3He']; NM=['no target','B$_4$C','$^3$He']; C=dict(zip(P,['#2a78d6','#c2703c','#2f7d4f'])); MISS=dict(none=(75,110),B4C=(168,203),**{'3He':(589,610)}); REL=dict(none=.144,B4C=.076,**{'3He':.054})
F=pd.read_csv('final.csv'); T=pd.read_csv('final_time.csv'); M=pd.read_csv('../hard/missing.csv')
fg,ax=plt.subplots(1,3,figsize=(10.5,3.8),sharey=True)
for a,p,n in zip(ax,P,NM):
    m=M[M.per==p]; s=m.missing.sum(); c=np.sqrt(m.t0*m.t1); t=T[(T.per==p)&T.part.str.startswith('steel posts')]; ed=np.r_[t.t0,19.95]
    a.stairs(t.frac,ed,color=C[p],label='added iron (steel posts)'); a.fill_between(ed,np.r_[t.frac-t.e,(t.frac-t.e).iloc[-1]],np.r_[t.frac+t.e,(t.frac+t.e).iloc[-1]],step='post',color=C[p],alpha=.2,lw=0); a.errorbar(c,m.missing/s,np.hypot(m.e_data,m.e_g4)/s,fmt='ko',ms=4,label='missing pulses'); a.set(xscale='log',title=n,xlabel='time since the flash [ms]'); a.set_xticks([1,2,5,10,20],['1','2','5','10','20']); a.minorticks_off(); a.axhline(0,c='.7',lw=.7)
ax[0].set_ylabel('share of the pulses of 3–7 MeV\nper time bin'); ax[0].legend(frameon=False,fontsize=8.5,loc='upper left'); fg.tight_layout(); fg.savefig('fig_time_targets.png',dpi=150)
G=[('allowed by photos and documents',F.not_contradicted,'#2f7d4f'),('+ columns, chamber and flange as steel',F.part.str.startswith(('column','vacuum')),'#e0b9a0'),('+ all lead pieces as steel',F.part.str.startswith('all lead'),'#e9e0dc')]
fg,ax=plt.subplots(figsize=(7.2,4.8)); b=np.zeros(3); X=np.arange(3)
for l,q,c in G:
    v=np.array([F[q&(F.per==p)].gain.sum()/MISS[p][0] for p in P]); e=np.array([(F[q&(F.per==p)].e_gain**2).sum()**.5/MISS[p][0] for p in P]); ax.bar(X,v,.5,bottom=b,color=c,label=l); b+=v; ax.errorbar(X,b,e,fmt='none',ecolor='.35',capsize=3)
po=F[F.part.str.startswith('steel posts')].set_index('per'); ax.errorbar(X+.34,[po.gain[p]/MISS[p][0] for p in P],[po.e_gain[p]/MISS[p][0] for p in P],fmt='s',c='#2a78d6',ms=6,label='130 kg of steel 0.57 m from the axis')
ax.axhline(1,c='k',lw=1); [ax.fill_between([x-.45,x+.45],1-REL[p],1+REL[p],color='k',alpha=.12,lw=0) for x,p in zip(X,P)]; [ax.plot([x-.45,x+.45],[MISS[p][1]/MISS[p][0]]*2,'k:',lw=1.2,label='lack for a beam edge without lead' if x==0 else None) for x,p in zip(X,P)]
ax.set_xticks(X,NM); ax.set_ylabel('added pulses / missing pulses (3–7 MeV)'); ax.set_ylim(0,2.7); ax.legend(frameon=False,fontsize=8.5,loc='upper right'); fg.tight_layout(); fg.savefig('fig_size.png',dpi=150)
K=pd.read_csv('perkg.csv'); fg,ax=plt.subplots(figsize=(7.2,4.8))
for p,n in zip(P,NM):
    for Z,mk in ((26,'o'),(29,'^')):
        k=K[(K.per==p)&(K.Z==Z)&(K.per_kg>0)]; ax.errorbar((k.d0+k.d1)/2000,k.per_kg,np.minimum(k.e_kg,.99*k.per_kg),fmt=mk,c=C[p],ms=5,mfc=C[p] if Z==26 else 'w',label=f'{"iron" if Z==26 else "copper"}, {n}')
ax.set(yscale='log',xlabel='distance from the capsule [m]',ylabel='pulses of 3–7 MeV per kg and 7×10$^{12}$ protons'); ax.legend(frameon=False,fontsize=8.5); fg.tight_layout(); fg.savefig('fig_perkg.png',dpi=150)
Fe=dict(Fe=.985,steel=.985,SS=.69,elec=.27); Cu=dict(Cu=1.,elec=.10,cable=.44); R=[]
for p,d in zip(P,('9-10 July','14-15 July','from 15 July')):
    i=pd.read_csv(f'inv_{p}.csv'); i=i[i.kg>0]
    for j,(a,b) in enumerate(((0,300),(300,500),(500,700),(700,1000),(1000,1500),(1500,2000),(2000,3000),(3000,4000))): R.append(dict(per=p,dates=d,d0_mm=a,d1_mm=b,iron_kg=(i[f's{j}']*i.mat.map(Fe).fillna(0)).sum(),copper_kg=(i[f's{j}']*i.mat.map(Cu).fillna(0)).sum()))   # mass really inside the shell
R=pd.DataFrame(R).round(2); R.to_csv('periods.csv',index=False); print(R.pivot(index=['d0_mm','d1_mm'],columns='per',values=['iron_kg','copper_kg']).to_string())
