import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
h=pd.read_csv('ms_hist.csv'); m=pd.read_csv('ms.csv'); L=dict(ss='single scattering',opt4='option4 (used)',opt0='option0',pen='Penelope'); C=dict(ss='k',opt4='#2a6fbb',opt0='#d9822b',pen='#3a9a5b')
f,a=plt.subplots(1,2,figsize=(10,3.8))
for k in L: a[0].step(np.r_[h.lo,1],np.r_[h[k],h[k].iloc[-1]],where='post',color=C[k],label=L[k],lw=2 if k=='ss' else 1.3)
a[0].set(xlabel='slope difference from the line to the capsule',ylabel='second electrons per 72170 started',xlim=(0,1),title='Same electrons, different scattering models'); a[0].legend(frameon=False); q=m[m.E=='.3-1.5 MeV'].set_index('model').loc[['opt4','gs','wvi','opt0','pen']]
for i,(c,n,o) in enumerate((('wall','reach the wall','o'),('off2','difference > 0.2','s'),('off3','difference > 0.3','^'))): a[1].errorbar(np.arange(5)+.18*(i-1),q[c+'_r'],q[c+'_e'],fmt=o,label=n)
a[1].axhline(1,color='k',lw=.8); a[1].set(xticks=range(5),xticklabels=['option4\n(used)','GS','WentzelVI','option0','Penelope'],ylabel='ratio to single scattering',ylim=(.85,1.15),title='0.3-1.5 MeV'); a[1].legend(frameon=False); plt.tight_layout(); plt.savefig('fig1_scattering.png',dpi=130); plt.close()
o=pd.read_csv('full.csv'); f,a=plt.subplots(1,2,figsize=(10,3.8),sharey=True); S=[('two at capsule, turned','births turned at random (old)','#999999'),('two at capsule, as born','births as simulated','#2a6fbb'),('complete, own','complete decays, births as simulated','k')]
for x,c,t in ((a[0],'wall','Wall hits, no track asked'),(a[1],'trk','Second tracks')):
    for i,(s,n,k) in enumerate(S): z=o[(o['sample']==s)&(o.arm!='ACD')]; x.errorbar(np.arange(4)+.18*(i-1),z[c+'_r'],z[c+'_er'],fmt='o',color=k,label=n)
    x.axhline(1,color='k',lw=.8); x.set(xticks=range(4),xticklabels=list('ABCD'),xlabel='second chamber',title=t)
a[0].set(ylabel='data / Geant4',ylim=(0,2.6)); a[0].legend(frameon=False,fontsize=8.5,loc='lower left'); plt.tight_layout(); plt.savefig('fig2_arms.png',dpi=130)
