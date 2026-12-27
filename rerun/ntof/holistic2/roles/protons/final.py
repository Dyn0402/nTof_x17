"""final.py -- per-year summary, neutrons-per-recorded-proton factors, 12B propagation, figures. Needs years.csv ring.csv mon21.csv drift.csv mem.csv absol inputs."""
import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False})
D=pd.read_csv('years.csv'); D=D[D.th.notna()]; r=D.run
G=[('flux run, 20 Aug - 14 Sep 2021',r.between(211728,211848)&~r.between(211818,211832)),('7-10 Sep 2021',r.between(211818,211832)),('18 Sep - 30 Oct 2021',r.between(211903,212360)),('4-10 Nov 2021',r.between(212392,212440)),('2022',r.between(213000,215000)),('2023',r.between(215100,216400)),('Jun-Oct 2024',r.between(218300,219400)),('Feb-May 2026',r.between(222700,223800)),('2 Jul - 10 Aug 2026',r.between(224269,224718)&~r.isin([224470,224471,224473,224474,224661]))]
S=[]
for n,q in G:
    z=D[q]; z=z[(z.n>300)&z.fa1.between(.4,.6)]; d=dict(period=n,runs=len(z))
    for w in('th','ep','ev','kev'): d[w]=z[w].median(); d['rms_'+w]=z[w].std()/z[w].mean()
    S.append(d)
S=pd.DataFrame(S)
for w in('th','ep','ev','kev'): S[w+'/flux run']=S[w]/S[w][0]
S['th/ep rel']=S['th/flux run']/S['ep/flux run']; S.to_csv('sili_years.csv',index=False); print(S.round(4).to_string())
M=pd.read_csv('mon21.csv'); a=M[M.run.isin([211790,211805,211838,211844,211847,211848])]; b=M[M.run.isin([212392,212395,212398,212401])]
print('Nov/Sep 2021'); print((b[b.det!='PPAC'].groupby(['det','n','win']).counts.mean()/a[a.det!='PPAC'].groupby(['det','n','win']).counts.mean()).dropna().round(4).to_string())
R=pd.read_csv('ring.csv'); R=R[(R.cl=='ded')&(R.day>'2021')]; f=R[R.day.between('2021-08-20','2021-09-14')]; c=R[R.day>='2026-07-20']
for k in('p/ring','p/b203'): print(k,'flux run %.4f (rms %.4f), campaign %.4f (rms %.4f), ratio %.4f'%(f[k].mean(),f[k].std(),c[k].mean(),c[k].std(),c[k].mean()/f[k].mean()))
# propagation
g=np.random.default_rng(2); n=400000; e=lambda s:np.exp(g.normal(0,s,n)); old=1.93; sr=np.log(2.42/1.54)/2
for nm,cen,s in(('calibration change and its error, real yield +-2 %',1/.98,.022),('same with +-5 % for a change nobody monitored',1/.98,.055),('silicon monitor taken at face value 0.915',1/.915,.021)):
    x=old*cen*np.exp(g.normal(0,np.hypot(sr,s),n)); print('12B measured/predicted:',nm,'%.2f (%.2f-%.2f)'%tuple(np.percentile(x,[50,16,84])),'P(<1) %.4f'%(x<1).mean())
# figures
fig,ax=plt.subplots(2,1,figsize=(8,5.6),sharex=False)
t=pd.to_datetime('20'+(D.date%1000000).astype(int).astype(str).str.zfill(6),format='%Y%m%d'); ok=(D.n>300)&D.fa1.between(.4,.6)&D.th.between(320,410)
i=np.zeros(len(D)); 
segs=[('2021-08-05','2021-11-13'),('2022-01-01','2024-12-31'),('2026-02-01','2026-08-11')]; plt.close(fig)
fig,ax=plt.subplots(1,3,figsize=(9,4.6),sharey=True,gridspec_kw=dict(width_ratios=[1.3,1,1.6],wspace=.06))
for A,(u,v) in zip(ax,segs):
    q=ok&(t>=u)&(t<=v)
    for w,co,l in(('th','#1f77b4','10-100 meV'),('ep','#d95f02','0.1-1 eV'),('ev','#4d9a57','1-100 eV')): A.errorbar(t[q],D[w][q]/S[w][0],yerr=D['e_'+w][q]/S[w][0],fmt='.',ms=4,lw=.6,color=co,label=l)
    A.axhline(1,color='.5',lw=.8,ls='--'); A.tick_params(axis='x',rotation=35,labelsize=9); A.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5)) if False else A.set_xticks(pd.date_range(u,v,periods=5)[:-1]); A.xaxis.set_major_formatter(__import__('matplotlib.dates',fromlist=['x']).DateFormatter('%b %Y'))
    RR=R[(R.day>=u)&(R.day<=v)]; A.plot(pd.to_datetime(RR.day),.994/RR['p/ring'],'k^',ms=5,mfc='none',label='expected from the calibration\n(1 / (BCT477 / PS ring))')
ax[0].axvspan(pd.Timestamp('2021-08-20'),pd.Timestamp('2021-09-14'),color='.9',zorder=0); ax[0].text(pd.Timestamp('2021-08-18'),.858,'flux run',fontsize=9.5); ax[0].set_ylim(.85,1.05); ax[0].set_ylabel('counts per recorded proton / flux run'); ax[2].legend(fontsize=9,frameon=False,loc='upper right'); fig.suptitle('Silicon monitor per recorded proton, 2021 to 2026',fontsize=11.5); fig.subplots_adjust(bottom=.17,top=.92,left=.09,right=.98); fig.savefig('fig_years.png',dpi=150); plt.close()
O=pd.read_csv('mem.csv'); O=O[O.per=='camp odd']; fig,ax=plt.subplots(figsize=(7.5,5))
for c,mk in(('par','o'),('ded','s')):
    z=O[O.cl==c]; n0=(z.N/z.eN**2).sum()/(1/z.eN**2).sum(); p0=z.pk.mean(); nm={'par':'parasitic','ded':'dedicated'}[c]
    ax.errorbar(z.i8,z.N/z.N.iloc[0],yerr=z.eN,fmt=mk,color='#1f77b4',label='silicon monitor, '+nm); ax.errorbar(z.i8,z.pk/z.pk.iloc[0],yerr=z.epk,fmt=mk,mfc='none',color='k',label='pick-up, '+nm)
x=np.linspace(0,.9,5); ax.plot(x,1+.05*x,color='#d95f02'); ax.fill_between(x,1+.048*x,1+.052*x,color='#d95f02',alpha=.3); ax.text(.42,1.028,'$^{12}$B triggers per proton: +5 % per unit',color='#d95f02',ha='right'); ax.set_xlabel('earlier charge in units of the own pulse, decay 1.21 s'); ax.set_ylabel('per recorded proton, relative to no earlier charge'); ax.legend(frameon=False,fontsize=9); ax.set_ylim(.99,1.05); fig.tight_layout(); fig.savefig('fig_memory.png',dpi=150); plt.close()
z=pd.read_csv('ring.csv'); z=z[(z.cl=='ded')&(z.day>'2021')].reset_index(drop=True); fig,ax=plt.subplots(figsize=(8.5,5)); 
for k,l,co,mk in(('ring','PS ring transformer','k','o'),('b203','F16.BCT203','#1f77b4','s'),('b372','F16.BCT372','#d95f02','^')):
    q=z['p/'+k].notna()&(z['s_'+k]<.04); ax.errorbar(z.index[q],z['p/'+k][q],yerr=z['s_'+k][q]/np.sqrt(z.n[q]),fmt=mk,color=co,ms=5,label='BCT477 / '+l)
ax.axhline(1,color='.5',ls='--',lw=.8); ax.set_xticks(z.index[::2]); ax.set_xticklabels(z.day[::2],rotation=60,fontsize=8.5); ax.set_ylabel('ratio of protons, dedicated pulses'); ax.legend(frameon=False,fontsize=9.5); fig.tight_layout(); fig.savefig('fig_ring.png',dpi=150)
