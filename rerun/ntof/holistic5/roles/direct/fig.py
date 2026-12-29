import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=pd.read_csv('fit3b.csv'); f=lambda s:[float(v) for v in s.split('+-')]; fig,ax=plt.subplots(1,2,figsize=(8.6,3.6)); C=dict(Fe='#1f5fa8',Cu='#c8641e',Cl='#3c8f5a',mix='#777777'); N=dict(Fe='iron',Cu='copper',Cl='chlorine',mix="Geant4's mixture")
for a,k,t in((ax[0],'P','Direct neutrons, data / Geant4 (P)'),(ax[1],'H','Photons of other captures, data / Geant4 (H)')):
    for j,s in enumerate(C):
        r=R[(R.edge=='lead')&(R.src==s)&(R.bins=='3.6-20')&(R.model=='M3')].iloc[0]; v=np.array([f(r[f'{k}_{p}']) for p in('none','B4C','3He')]); a.errorbar(np.arange(3)+(j-1.5)*.13,v[:,0],v[:,1],fmt='o',ms=4.5,color=C[s],label=N[s])
    a.axhline(1,color='k',lw=.7); a.set_xticks(range(3),['no target','B4C','3He']); a.set_title(t,fontsize=10); a.set_ylim(0,6.1 if k=='H' else 2.4)
ax[0].plot([1],[1.3],marker='_',ms=34,color='k'); ax[0].annotate('disc 4 mm\nfurther out',(1.0,1.3),xytext=(1.32,1.75),fontsize=8,arrowprops=dict(arrowstyle='-',lw=.6)); ax[1].legend(fontsize=8,title='spectrum of the extra photons',title_fontsize=8); fig.tight_layout(); fig.savefig('fig_direct.png',dpi=150)
