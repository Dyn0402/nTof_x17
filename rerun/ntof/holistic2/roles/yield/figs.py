import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt,json
plt.rcParams.update({'font.size':10.5,'axes.edgecolor':'#888','axes.labelcolor':'#333','xtick.color':'#555','ytick.color':'#555','axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'figure.dpi':150}); C=['#3b6fb6','#c8553d','#4b9b6e','#8a63a8']
from fold import shapes,E,F,D,f
S=shapes(); d=pd.read_csv('fold.csv').set_index('shape'); fig,ax=plt.subplots(figsize=(7.5,5))
for (n,l),c in zip((('TALYS-1.6','TALYS-1.6'),('ENDF/B-VIII.0','ENDF/B-VIII.0'),('G4-Binary','Geant4 Binary'),('G4-INCL','Geant4 INCL'),('JENDL/HE-2007','JENDL/HE-2007')),C+['#999']):
    k=68.5/d.N_EAR1[n]; ax.plot(E,f(S[n])*k,color=c,lw=1.6,label=f'{l} (x {k:.2f})')
x=np.arange(16,26)-.5+.5; y=np.array([18.4,28.4,46.6,40.0,53.3,69.9,75.3,69.1,67.3,52.7]); ax.plot(x,y,'ko',ms=4,label='n_TOF, carbon (n,p), all protons'); w=F*(E>5); ax.fill_between(E,0,w/w[(E>13)&(E<200)].max()*35,color='#ddd',zorder=0,label='EAR2 flux E dN/dE (arb.)')
ax.set(xscale='log',xlim=(12,400),ylim=(0,95),xlabel='Neutron energy (MeV)',ylabel=r'$^{12}$C(n,p)$^{12}$B cross section (mb)'); ax.set_xticks([15,20,30,50,100,200,400],[15,20,30,50,100,200,400]); ax.minorticks_off(); ax.legend(fontsize=9); fig.tight_layout(); fig.savefig('fig_xs.png'); plt.close()
b=json.load(open('budget.json')); col=pd.read_csv('column.csv').set_index('cfg'); Z=pd.read_csv('poses.csv'); Z['E']=Z.E.astype(str); z=Z[(Z.sel=='even')&(Z.E=='3.3')]; cf=[('q6','(6, 0)'),('q8','(8, 2)'),('q10','(10, 3)'),('q12','(12, 6)')]; cf=[c for c in cf if c[0] in set(z.cfg)]
fig,ax=plt.subplots(figsize=(7.5,5))
for i,(a,c) in enumerate(zip('ABCD',C)): t=z[z.arm==a].set_index('cfg').loc[[k for k,_ in cf]]; ax.errorbar(np.arange(len(cf))+(i-1.5)*.07,t.N,np.hypot(t.stat,.05*t.N),fmt='o',color=c,ms=5,label=f'Arm {a}')
o=Z[(Z.sel=='odd')&(Z.E=='3.3')]
for i,(a,c) in enumerate(zip('ABCD',C)): t=o[o.arm==a].set_index('cfg').loc[[k for k,_ in cf]]; ax.plot(np.arange(len(cf))+(i-1.5)*.07,t.N,'x',color=c,ms=5)
ax.axhspan(b['meas_capsule'][0]-b['meas_capsule'][1],b['meas_capsule'][0]+b['meas_capsule'][1],color='#eee',zorder=0); ax.set_xticks(range(len(cf)),[l for _,l in cf]); ax.set(xlabel='Beam position relative to the capsule axis, x and z (mm)',ylabel=r'Capsule $^{12}$B decays per pulse needed',ylim=(700,1400)); ax.legend(ncol=4,fontsize=9.5,loc='upper right'); fig.tight_layout(); fig.savefig('fig_arms.png'); plt.close()
A=pd.read_csv('azim.csv'); fig,ax=plt.subplots(figsize=(7.5,5)); x=np.r_[A.phi,360]
for a,c in zip('ABCD',C): ax.plot(x,np.r_[A[a],A[a][0]],'o-',color=c,ms=4,lw=1.5,label=f'Arm {a}')
for p,a,c in((0,'D',C[3]),(90,'A',C[0]),(180,'B',C[1]),(270,'C',C[2]),(360,'D',C[3])): ax.text(p,8.3,f'towards {a}',ha='center',color=c,fontsize=9.5)
ax.set_xticks(range(0,361,45)); ax.set(xlabel='Place of the decay on the wrap, azimuth (degrees)',ylabel='Triggers per 1000 decays, plastic > 3.3 MeV',ylim=(7.5,30),xlim=(-25,385)); ax.legend(ncol=4,fontsize=9.5,loc='upper right'); fig.tight_layout(); fig.savefig('fig_side.png'); plt.close()
fig,ax=plt.subplots(figsize=(7.5,3.6)); L=[('Predicted, tracks + arm rates pose',b['pred_atoms'],C[0]),('Predicted, pose (6, 0)',(627,.17*627),C[0]),('Measured, capsule',b['meas_capsule'],'k')]
for i,(l,(v,e),c) in enumerate(L): ax.errorbar(v,i,xerr=e,fmt='o',color=c,capsize=3)
ax.set_yticks(range(3),[l for l,_,_ in L]); ax.set(xlabel=r'$^{12}$B atoms in the capsule wrap per 7$\times$10$^{12}$ protons',ylim=(-.6,2.6),xlim=(300,1300)); fig.tight_layout(); fig.savefig('fig_yield.png'); plt.close()
g=pd.read_csv('bars_pose.csv'); g=g[g.key.str.startswith('W')]; fig,ax=plt.subplots(figsize=(7.5,4.8))
for i,a in enumerate('ABCD'): t=g[(g.cfg=='q10')&(g.key.str[1]==a)]; m=np.average(t.N,weights=1/t.stat**2); ax.errorbar(np.arange(1,5)+(i-1.5)*.08,t.N/m,t.stat/m,fmt='o',color=C[i],ms=5,label=f'Arm {a}')
ax.axhline(1,color='#999',lw=1); ax.set_xticks([1,2,3,4]); ax.set(xlabel='Wall group',ylabel='Data / simulation (each arm normalised)',ylim=(.6,1.7)); ax.legend(); fig.tight_layout(); fig.savefig('fig_groups.png'); plt.close()
R=pd.read_csv('rise.csv'); Q=pd.read_csv('../../holistic/yields/drift.csv').drop_duplicates('ep'); eps=list(Q.ep); fig,ax=plt.subplots(1,2,figsize=(9.5,4.4)); 
for i,(a,l) in enumerate((('ABC','A, B, C'),('D','D'))):
    for ws,mk,n,fc in((['4-8','8-12'],'o','captures 4-12 ms',True),(['30-40','40-79'],'s','12B 30-79 ms',False)):
        z=R[R.arm.isin(list(a))&R.w.isin(ws)].groupby('ep').agg(y=('y','sum'),e=('e',lambda x:np.sqrt((x**2).sum()))).loc[eps]; r=z.y.iloc[2:6].mean(); ax[0].errorbar(np.arange(7)+(i*2+(not fc))*.08-.12,z.y/r,z.e/r,fmt=mk,color=C[i],mfc=C[i] if fc else 'white',ms=5,label=f'{l}: {n}')
ax[0].axhline(1,color='#999',lw=1); ax[0].set_xticks(range(7),[e.replace(' ','\n',1) if len(e)<10 else e.replace('-','-\n') for e in eps],fontsize=8); ax[0].set(ylabel='Triggers per proton, relative',ylim=(.92,1.075)); ax[0].legend(fontsize=8.5,loc='upper left')
m=pd.read_csv('mon.csv'); m=m[(m.run>=224540)&(m.n>300)]; ref=(m.run>=224597)&(m.run<=224672); ax[1].plot(m.run,m.S_mid/m.S_mid[ref].mean(),'o',color=C[2],ms=3.5,label='Silicon monitor, 1-8 ms'); ax[1].plot(m.run,m.pk_par/m.pk_par[ref].mean(),'s',color=C[3],ms=3,label='Beam pick-up'); ax[1].axhline(1,color='#999',lw=1); ax[1].set(xlabel='n_TOF run',ylabel='Per proton, relative',ylim=(.92,1.075)); ax[1].set_xticks([224550,224600,224650,224700]); ax[1].legend(fontsize=9); fig.tight_layout(); fig.savefig('fig_rise.png')
