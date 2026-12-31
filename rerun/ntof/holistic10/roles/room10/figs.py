"""figs.py -- fig1_hard, fig2_time, fig3_share from page.csv, hard_time.csv, budget.csv, final10.csv"""
import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False}); C=dict(none='#666666',B4C='#2a78d6',**{'3He':'#c2571a'}); N=dict(none='No target',B4C='B$_4$C disc',**{'3He':'$^3$He capsule'}); P=list(C)
g=pd.read_csv('page.csv').set_index(['target','case']); f=pd.read_csv('final10.csv'); f=f[f['quantity']=='hard 3-7'].set_index('target')
fig,ax=plt.subplots(1,2,figsize=(11,4.4)); old=dict(none=(1.58,.05),B4C=(2.08,.06),**{'3He':(2.4,.1)}); O=[]
for i,p in enumerate(P):
    r,e=f.data_new[p],np.hypot(f.stat[p],f.scale[p]); ax[0].errorbar(i-.12,*old[p],fmt='o',mfc='w',color=C[p],ms=8,capsize=0); ax[0].errorbar(i+.12,r,e,fmt='o',color=C[p],ms=8); ax[0].text(i+.2,r,f'{r:.2f}',va='center'); ax[0].text(i-.2,old[p][0],f'{old[p][0]:.2f}',va='center',ha='right',color='#777')
    for k,c,x in(('page as printed','w',-.12),('new, page method',C[p],.12)): q=g.loc[(p,k)]; ax[1].errorbar(i+x,100*q.share,100*q.eshare,fmt='o',mfc=c,color=C[p],ms=8); O.append(dict(target=p,case=k,share=q.share,err=q.eshare))
    O.append(dict(target=p,case='ratio old',share=old[p][0],err=old[p][1])); O.append(dict(target=p,case='ratio new',share=r,err=e))
ax[0].axhline(1,color='k',lw=.8); ax[0].set(ylim=(0,3),ylabel='pulses of 3 to 7 MeV, data / Geant4',title='The ratios change by less than 11 %'); ax[1].set(ylim=(0,100),ylabel='not explained [% of the measured pulses]',title='The missing share stays far from zero')
for a in ax: a.set_xticks(range(3),[N[p] for p in P]); a.set_xlim(-.6,2.6)
fig.text(.5,.01,'open: page of 31 December (left panel: statistical errors only)     filled: ROOM1231 (all errors)',ha='center',fontsize=10); fig.tight_layout(rect=(0,.05,1,1)); fig.savefig('fig1_hard.png',dpi=140); pd.DataFrame(O).to_csv('fig1_hard.csv',index=False)
t=pd.read_csv('hard_time.csv'); fig,ax=plt.subplots(figsize=(7.5,4.4))
for j,p in enumerate(P): q=t[t.target==p]; ax.errorbar(q.x*(1+.02*(j-1)),q.ratio,q.err,fmt='o',color=C[p],mfc='w' if j==1 else C[p],label=N[p])
ax.axhline(1,color='k',lw=.8); ax.set(xscale='log',ylim=(0,3.6),xlabel='time since the flash [ms]',ylabel='pulses of 3 to 7 MeV, data / Geant4',title='Excess against time, new Geant4 (statistical errors)'); ax.set_xticks([1,2,5,10,20],['1','2','5','10','20']); ax.minorticks_off(); ax.legend(frameon=False); fig.tight_layout(); fig.savefig('fig2_time.png',dpi=140)
b=pd.read_csv('budget.csv'); L=['page','place of the runs\n(first fit)','+ bound hydrogen','+ exit window, air','ROOM1231,\nas simulated','ROOM1231,\nfinal place']; b=b.iloc[:6]; fig,ax=plt.subplots(figsize=(9.5,4.4)); x=np.arange(6)
ax.plot(x-.06,b['al/page'],'o',color='#2a78d6',ms=8,label='captures in the aluminium, 3 to 16 ms'); ax.plot(x+.06,b['he/page'],'s',color='#c2571a',ms=8,label='share absorbed in $^3$He, 8 to 25 ms'); ax.set_xticks(x,L,fontsize=9.5); ax.set(ylim=(.86,1.02),ylabel='relative to the value on the page',title='Where the lower numbers of the capsule come from'); ax.legend(frameon=False,loc='upper right'); fig.tight_layout(); fig.savefig('fig3_capsule.png',dpi=140); b.to_csv('fig3_capsule.csv',index=False)
