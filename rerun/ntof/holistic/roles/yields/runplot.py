"""runplot.py -- yields against run: full trees (triggers in four time windows per proton, plus 12B and capture part), DREAM triggers (dead-time corrected) and tracks per proton -> fig_run_yields.png, run_yields.csv"""
from tau import *; import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
rows=[]
for r in sorted(B_.run.unique()):
    q=B_[B_.run==r].q.sum(); nb=(B_.run==r).sum(); t=T_.t[T_.run==r].values; s=S_.t[S_.run==r].values; d=dict(run=r,Q=q)
    for n,(l,h) in dict(cap=(4,12),late=(30,79)).items(): k=((t>=l)&(t<h)).sum(); c=((s>=l)&(s<h)).sum(); d[n]=(k-c-23.46*(h-l)*1e-3*nb)/q; d['e_'+n]=(k+c)**.5/q
    d['b12']=d['late']/(np.exp(-30/29.14)-np.exp(-79/29.14))/1.03; d['e_b12']=d['e_late']/d['late']*d['b12']; d['cap']-=d['b12']*(np.exp(-4/29.14)-np.exp(-12/29.14)); rows.append(d)
R=pd.DataFrame(rows); R.to_csv(D+'run_yields.csv',index=False)
def stat(y,e): w=1/e**2; m=(y*w).sum()/w.sum(); return m,w.sum()**-.5,((y-m)**2*w).sum(),len(y)-1
for n in('cap','b12'): m,em,c,nd=stat(R[n],R['e_'+n]); print(n,'mean %.2f+-%.2f chi2 %.0f/%d rms of ratio %.3f'%(m,em,c,nd,(R[n]/m).std()),'excess scatter %.4f'%max(0,((R[n]/m).var()-(R['e_'+n]/m).pow(2).mean()))**.5)
print(R.round(2).to_string())
K=pd.read_csv(D+'trkrun.csv'); S=pd.read_csv(D+'../trigger/sub_ntof.csv'); L=pd.read_csv(D+'../trigger/livetime_sub.csv'); nt=L.groupby('run').ntof.mean(); K['nt']=K.run.map(nt)
plt.rcParams.update({'font.size':10.5}); fg,ax=plt.subplots(3,1,figsize=(8.2,8),sharex=True,gridspec_kw=dict(hspace=.08)); x=R.run-224000
for a,n,c,l in((ax[0],'cap','#e6842a','captures, 4–12 ms'),(ax[1],'b12','#2c7fb8','$^{12}$B')): m=stat(R[n],R['e_'+n])[0]; a.errorbar(x,R[n]/m,R['e_'+n]/m,fmt='o',ms=3.5,color=c,lw=.8,label=l+f' (full trees, mean {m:.1f} per 7×10$^{{12}}$ p)'); a.axhline(1,color='grey',lw=.7); a.set_ylim(.88,1.12); a.set_ylabel('relative to mean')
y=K.trig_per_1e12*(K.p>1e16).replace(False,np.nan); ax[1].plot(K.nt-224000,y/np.nanmean(y),'s',ms=3.5,mfc='none',color='k',label='DREAM triggers 25–74 ms, dead-time corrected')
for a,c in zip('ACD',('#c0392b','#1a9850','#7b3294')): y=K['trk_per_1e12_'+a]*(K.p>1e16).replace(False,np.nan); ax[2].errorbar(K.nt-224000,y/np.nanmean(y),y/np.nanmean(y)/np.sqrt(K['trk'+a].clip(lower=1)),fmt='o',ms=3.5,color=c,lw=.8,label=f'gated tracks {a}, 25–74 ms')
y=K['trk_per_1e12_B']*(K.p>1e16).replace(False,np.nan); ax[2].axhline(1,color='grey',lw=.7); ax[2].set_ylim(.88,1.12); ax[2].set_ylabel('relative to mean'); ax[2].set_xlabel('n_TOF run number − 224000')
for a in ax:
    a.legend(frameon=False,fontsize=8.5,loc='lower left',ncol=3 if a is ax[2] else 1); a.grid(alpha=.2); a.axvline(577,color='grey',ls=':',lw=.8); a.axvline(663.5,color='grey',ls=':',lw=.8)
ax[0].text(578,1.1,'access 27 July',fontsize=8.5); ax[0].text(664.5,1.1,'lead removed',fontsize=8.5); fg.savefig(D+'fig_run_yields.png',dpi=150,bbox_inches='tight')
for l,h in((224540,224577),(224578,224663),(224664,224720)): k=(R.run>=l)&(R.run<=h); print(l,h,{n:tuple(np.round(stat(R[k][n],R[k]['e_'+n])[:2],2)) for n in('cap','b12')})
