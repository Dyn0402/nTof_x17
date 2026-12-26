"""fig.py -- fig_two_chambers.png: opening angle of the two-chamber pairs against the background description (model_new_10.9_7.csv; the 25 % error of the simulation is common to the pairs that are added)."""
import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=pd.read_csv('model_new_10.9_7.csv'); P=[('A–C, 8–12 ms',['AC'],['8-12']),('A–C, 12–26 ms',['AC'],['12-26']),('A–C, 26–76 ms',['AC'],['26-76']),('A–D and C–D, 26–76 ms',['AD','CD'],['26-76']),('A–B and B–C, 8–76 ms',['AB','BC'],['8-12','12-26','26-76']),('B–D, 26–76 ms',['BD'],['26-76'])]
f,ax=plt.subplots(2,3,figsize=(11.4,7)); K=[('displaced','#bdbdbd','unrelated tracks (displaced time)'),('cosmic','#fdd49e','cosmic muons (beam off)'),('crossing','#9ecae1','one electron crossing both arms'),('two_e','#a1d99b','two electrons of one ¹²B decay (Geant4)')]
for a,(t,p,w) in zip(ax.flat,P):
    q=R[R.pair.isin(p)&R.win.isin(w)]; g=q.groupby('lo')[['data','displaced','cosmic','crossing','two_e','exp']].sum(); e=np.sqrt(q.assign(v=q.e_exp**2-(.25*q.two_e)**2).groupby('lo').v.sum().clip(lower=0)+(.25*g.two_e)**2); x=g.index.to_numpy()+5.; b=np.zeros(len(g))
    for k,c,l in K: a.bar(x,g[k],10,bottom=b,color=c,label=l); b=b+g[k].to_numpy()
    a.fill_between(np.repeat(np.r_[x-5,x[-1]+5],2)[1:-1],np.repeat(np.maximum(b-e,0),2),np.repeat(b+e,2),facecolor='none',edgecolor='#666',hatch='////',lw=0,label='uncertainty'); n=g.data.to_numpy(); m=n>0
    a.errorbar(x[m],n[m],np.sqrt(n[m]),fmt='o',color='k',ms=4,lw=1,label='data'); a.set_title(f'{t}: {n.sum():.0f} events, {b.sum():.1f} expected',fontsize=9.5); a.set_xlabel('opening angle [deg]'); a.set_ylabel('events per 10 deg'); a.spines[['top','right']].set_visible(False)
f.legend(*ax[0,0].get_legend_handles_labels(),ncol=3,loc='lower center',frameon=False,fontsize=9.5); f.tight_layout(rect=(0,.08,1,1)); f.savefig('../fig_two_chambers.png',dpi=140)
