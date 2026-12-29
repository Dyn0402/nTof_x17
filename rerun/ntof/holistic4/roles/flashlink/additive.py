"""additive.py -- test free of the gain: the target ratios of the flash charge. Model: measured = g (simulated + X), X the same for all targets. Measured ratios from charge_configs: B4C/3He .81 (.73-.90), 3He/none 1.54 (1.04-2.29) (log errors). -> additive.csv, fig_budget.png"""
import os,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
W=os.path.dirname(os.path.abspath(__file__))+'/'; R=pd.read_csv(W+'link.csv'); R=R[R.obs=='flash'].set_index('target'); S=R.base+R.field; e={'none':.066,'3He':.053,'B4C':.075}
X=np.arange(0,60,.05); c=((np.log((S['B4C']+X)/(S['3He']+X)/.81))**2/(np.log(.90/.73)/2)**2/(1+0)+(np.log((S['3He']+X)/(S['none']+X)/1.54))**2/(np.log(2.29/1.04)/2)**2)
# with the simulation's statistics
v=lambda a,b:((S[a]*e[a]/(S[a]+X))**2+(S[b]*e[b]/(S[b]+X))**2)
c=np.log((S['B4C']+X)/(S['3He']+X)/.81)**2/((np.log(.90/.73)/2)**2+v('B4C','3He'))+np.log((S['3He']+X)/(S['none']+X)/1.54)**2/((np.log(2.29/1.04)/2)**2+v('3He','none'))
i=c.argmin(); ok=X[c<c[i]+1]; print(f'X = {X[i]:.1f}e6 ({ok[0]:.1f}-{ok[-1]:.1f}), chi2 {c[i]:.2f}; X=0: chi2 {c[0]:.2f} for 2'); pd.DataFrame(dict(X=X,chi2=c)).to_csv(W+'additive.csv',index=False)
for t in S.index: print(t,f'sim {S[t]:.1f} + X {S[t]+X[i]:.1f}, data {R.data[t]:.1f}: g = {R.data[t]/(S[t]+X[i]):.2f}')
f,a=plt.subplots(1,2,figsize=(9.6,3.7),gridspec_kw=dict(width_ratios=[1.3,1])); T=['none','B4C','3He']; x=np.arange(3); r=R.loc[T]
a[0].bar(x,r.base,.5,color='#a9c8e6',label='simulated: beam'); a[0].bar(x,r.field,.5,bottom=r.base,color='#f0c9a8',label='simulated: field outside the beam')
lo={'none':11.2,'B4C':17.0,'3He':21.3}; hi={'none':32.2,'B4C':41.3,'3He':50.1}; a[0].errorbar(x,r.data,yerr=[[r.data[t]-lo[t] for t in T],[hi[t]-r.data[t] for t in T]],fmt='o',c='k',label='measured (HV current / gain)')
a[0].set_xticks(x,['no target','B4C','$^3$He capsule']); a[0].set(ylabel='primary electrons per chamber\nand 8.5e12 protons [1e6]',ylim=(0,55)); a[0].legend(frameon=False,fontsize=8,loc='upper left')
a[1].plot(X,c,c='#b4501e'); a[1].set(xlim=(0,40),ylim=(0,8),xlabel='missing charge, the same for all targets [1e6]',ylabel='chi2 of the two target ratios'); a[1].axhline(c[i]+1,c='.7',lw=.8,ls=':'); f.tight_layout(); f.savefig(W+'fig_budget.png',dpi=150)
