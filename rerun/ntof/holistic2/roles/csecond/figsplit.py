"""figsplit.py -- fig_splits.png: second tracks data / simulation (last round's prediction) against four properties, chambers A and C (pairprop_sm.csv)"""
import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False}); O='/media/ucla/work/ntof_pass2/holistic2/csecond/'; P=pd.read_csv(O+'pairprop_sm.csv'); print(P.columns.tolist(),P.iloc[:,1].unique())
P=P[P['var'].isin(['qmin','near','sep','tmax2'])].copy(); P['r']=P.data/P.expected; P['e']=P.r*np.hypot(P.data_err/P.data,P.expected_err/P.expected); L={'qmin':'charge of the weaker track (median = 1)','near':'miss distance of the nearer track at the source [mm]','sep':'distance between the two tracks [mm]','tmax2':'|tan| of the weaker track'}; fig,ax=plt.subplots(2,2,figsize=(9.5,6.4),sharey=True)
for x,(v,l) in zip(ax.flat,L.items()):
    for a,c,k in (('A','#1f6fb4',-1),('C','#c8501e',1)):
        g=P[(P.arm==a)&(P['var']==v)].reset_index(drop=True); i=np.arange(len(g)); w=1/g.e**2; m=(g.r*w).sum()/w.sum(); X=(((g.r-m)/g.e)**2).sum(); x.errorbar(i+.08*k,g.r,g.e,fmt='o',color=c,ms=5,label=f'Chamber {a}: mean {m:.2f}, χ²/ndf {X:.0f}/{len(g)-1}'); x.axhline(m,color=c,lw=.8,ls=':'); f=lambda q:'' if q>=999 else f'{q:g}'; x.set_xticks(i,[f'{f(lo)}–{f(hi)}' if hi<999 else f'>{f(lo)}' for lo,hi in zip(g.lo,g.hi)],fontsize=8)
    x.axhline(1,color='.6',lw=.8); x.set_xlabel(l); x.legend(frameon=False,fontsize=9,loc='upper center'); x.set_ylim(0,5.2)
for x in ax[:,0]: x.set_ylabel('data / simulation')
fig.tight_layout(); fig.savefig(O+'fig_splits.png',dpi=150)
