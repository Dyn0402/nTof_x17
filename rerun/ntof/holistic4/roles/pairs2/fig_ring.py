"""fig_ring.py -- A-C at 129.1-164.5 deg and above, by distance from the capsule axis, early and late -> fig_ring.png"""
import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10.5,'axes.edgecolor':'#666','axes.spines.top':False,'axes.spines.right':False}); O=pd.read_csv('fu_ring3.csv'); O['per']=np.where(O.win=='26-76','late','early'); g=O.groupby(['per','angle','ring'],sort=False)[['seen','bg','two_e','crossing','exp']].sum(); E=np.array([0,10,20,30,45,60.]); x=(E[1:]+E[:-1])/2; w=np.diff(E)
f,a=plt.subplots(2,2,figsize=(9.5,6.4),sharex=True)
for i,(per,t) in enumerate((('early','8-26 ms'),('late','26-76 ms'))):
    for j,(an,s) in enumerate((('region','129-164.5 deg'),('above','above 164.5 deg'))):
        q=g.loc[per,an]; b=np.zeros(5); X=a[i,j]
        for c,l,k in (('bg','unrelated and cosmic','#b9b9b9'),('crossing','one electron crossing','#7fb3d5'),('two_e','two electrons ($^{12}$B, Al)','#a3c9a8')): X.bar(x,q[c]/w*10,w,bottom=b,color=k,label=l); b=b+(q[c]/w*10).to_numpy()
        X.errorbar(x,q.seen/w*10,np.sqrt(np.maximum(q.seen,1))/w*10,fmt='o',ms=4,color='#222',label='data'); X.axvline(20,color='#999',lw=.8,ls=':'); X.set_title(f'{t}, {s}',loc='left',fontsize=10.5)
    a[i,0].set_ylabel('A-C pairs per 10 mm')
for X in a[1]: X.set_xlabel('distance of the vertex from the capsule axis [mm]')
h,l=a[0,0].get_legend_handles_labels(); f.legend(h,l,ncol=4,loc='lower center',frameon=False,fontsize=9.5); f.tight_layout(rect=(0,.05,1,1)); f.savefig('fig_ring.png',dpi=150)
