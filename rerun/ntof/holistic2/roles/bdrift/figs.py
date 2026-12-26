"""figs.py -- fig_voltage_time.png, fig_trace.png, fig_loss.png, fig_performance.png (from vtime.csv, loss.csv, state.parquet, sparks.csv, perf.csv, clean.csv, wallcheck.csv, kfit.csv)"""
import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from gas import *
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e8e8e8','axes.axisbelow':True,'legend.frameon':False,'savefig.dpi':170,'legend.fontsize':9})
COL=['#2a6fb0','#2e9d78','#d98a1f','#b8433f']; wB=water(33.2/R,700/GAP)
# 1 voltage against time
T=pd.read_csv('vtime.csv'); L=pd.read_csv('loss.csv'); fig,ax=plt.subplots(figsize=(7.5,5.4)); s=np.geomspace(1,3000,300)
for (nm,g),l,c in zip(T.groupby('leak',sort=False),L.itertuples(),COL):
    g=g[g.V>60]; ax.errorbar(g.s,g.V,np.hypot(g.eV,8),fmt='o',ms=4,color=c,label=f'{nm} µA leakage'); k=l.n-1; y=(l.V0**-k+k*l.rate500/500**l.n*s)**(-1/k); ax.plot(s,y,color=c,lw=1)
ax.axhline(700,color='#555',lw=1,ls='--'); ax.text(1.1,712,'supply, 700 V: what a connected cathode would show',fontsize=9,color='#555')
ax.plot(s,L.V0[0]*np.exp(-s/L.tau_exp[0]),color='#888',lw=1.2,ls=':',label=f'fixed resistor to ground (blue, best fit)')
ax.set_xscale('log'); ax.set_xlim(1,3300); ax.set_ylim(0,760); ax.set_xlabel('time since the last recharge [s]'); ax.set_ylabel('voltage between cathode and mesh [V]'); ax.legend(loc='upper right',bbox_to_anchor=(1.0,1.22),ncol=2); a2=ax.twinx(); a2.spines['right'].set_visible(True); a2.grid(False); a2.set_ylim(0,760/GAP); a2.set_ylabel('drift field [V/cm]'); fig.tight_layout(); fig.savefig('fig_voltage_time.png'); plt.close()
# 2 trace
O=pd.read_parquet('cache/state.parquet',filters=[('run','in',[116,147])]); S=pd.read_csv('sparks.csv'); fig,axs=plt.subplots(2,1,figsize=(8.5,6),sharey=True)
for ax,r in zip(axs,(116,147)):
    o=O[O.run==r].sort_values('t'); t=o.t.to_numpy(); w=3*3600; st=np.arange(t[0],t[-1]-w,1800); t0=max(st,key=lambda x:((o.since==0)&o.t.between(x,x+w)).sum()*(1 if r==147 else 1)+.001*o.t.between(x,x+w).sum()); o=o[o.t.between(t0,t0+w)]; h=(o.t-t0)/60; V=Vofv(o.v.to_numpy()/R,wB); ax.plot(h,V,'.',ms=3,color=COL[0],label='cathode voltage from the drift velocity, one point per pulse')
    d=S[(S.run==r)&(S.dip>3)&S.t.between(t0,t0+w)]; ax.plot((d.t-t0)/60,np.full(len(d),735),'v',color=COL[3],ms=6,label='dip of B’s drift supply (> 3 V, ≤ 1 s)'); ax.axhline(700,color='#777',lw=1,ls='--'); ax.set_ylim(0,770); ax.axhspan(0,140,color='#f0f0f0',zorder=0); ax.text(1,10,'grey: too low to be measured with tracks',fontsize=8.5,color='#666'); ax.set_ylabel('voltage [V]'); ax.set_title(f'run {r}: leakage {o.Ileak.median():.1f} µA',loc='left',fontsize=10.5); ax.set_xlim(0,180)
axs[1].set_xlabel('time [min]'); axs[0].legend(loc='upper right',bbox_to_anchor=(1,1.28),ncol=2,fontsize=8.5); fig.tight_layout(); fig.savefig('fig_trace.png'); plt.close()
# 3 loss
F=pd.read_csv('kfit.csv'); F=F[(F.gap<60)&(F.ek<.4)]; fig,(a,b)=plt.subplots(1,2,figsize=(9.5,4.2)); a.plot(F.I.clip(.01),F.k,'.',ms=4,color='#a9bfd4',label='one recharge'); e=[-1,.06,.4,.85,1.05,1.3,1.8,2.5,3.2,5]; q=[(g.I.mean(),np.exp(np.log(g.k).mean()),np.log(g.k).std()/len(g)**.5) for u,v in zip(e[:-1],e[1:]) for g in [F[(F.I>=u)&(F.I<v)]] if len(g)>4]; q=np.array(q); a.errorbar(q[:,0],q[:,1],q[:,1]*q[:,2],fmt='o',color=COL[3],label='mean'); a.set_xlabel('leakage current of B’s mesh side [µA]'); a.set_ylabel('decay speed after a recharge\n(1 = 250 V after about 110 s)'); a.legend(); a.set_ylim(0,2.4)
R_=[(400,33.2,0),(600,51.3,17),(700,81.7,309),(800,195.9,1126)]
for i,(v,h,n) in enumerate(R_):
    if n: b.errorbar(v,n/h,n**.5/h,fmt='o',color=COL[0])
    else: b.errorbar(v,2.3/h,yerr=1.2/h,uplims=True,fmt='_',color=COL[0]); b.text(v,2.9/h,'none in 33 h\n(200–500 V)',ha='center',fontsize=9)
b.set_yscale('log'); b.set_ylim(.02,12); b.set_xlim(300,850); b.set_xlabel('set voltage of B’s drift supply [V]'); b.set_ylabel('current pulses per hour (runs 1–82)'); fig.tight_layout(); fig.savefig('fig_loss.png'); plt.close()
# 4 performance
K=pd.read_csv('clean.csv'); W=pd.read_csv('wallcheck.csv'); import re; t1=[re.split(r'[ +\-=]+',l) for l in open('test1.log')]; txt=open('test1.log').read().split('tuning')[0]; P=np.array([[float(x) for x in m] for m in re.findall(r'v (\d+)-(\d+) n=(\d+) x ([\d.]+)\+-([\d.]+) core ([\d.]+) .*? y ([\d.]+)\+-([\d.]+) core ([\d.]+)',txt)]); P=P[P[:,0]>=4]; vc=(P[:,0]+P[:,1])/2; V=Vofv(vc/R,wB)
fig,ax=plt.subplots(1,3,figsize=(12,4)); ax[0].errorbar(V,P[:,3]/1.056/.958,P[:,4],fmt='o',ms=4,color=COL[0],label='x'); ax[0].errorbar(V,P[:,6]/1.045/.816,P[:,7]/.816,fmt='s',ms=4,color=COL[2],label='y'); ax[0].axhline(1,color='#777',lw=1); ax[0].set_ylabel('scale of the corrected tangent'); ax[0].set_ylim(.8,1.3); ax[0].legend()
ax[1].plot(V,P[:,5]/1.056,'o',ms=4,color=COL[0],label='B, x'); ax[1].plot(V,P[:,8]/1.045,'s',ms=4,color=COL[2],label='B, y'); ax[1].axhline(.0665,color=COL[0],lw=1,ls='--'); ax[1].axhline(.136,color=COL[2],lw=1,ls='--'); ax[1].text(690,.06,'A, x',ha='right',va='top',color=COL[0],fontsize=9); ax[1].text(690,.13,'A, y',ha='right',va='top',color=COL[2],fontsize=9); ax[1].set_ylim(0,.38); ax[1].set_ylabel('spread of the tangent about\nthe capsule direction'); ax[1].legend()
q=K[(K.time=='late')]; mid={'I: > 24':28,'II: 14-24':18.5,'III: 8-14':10.8,'IV: 5-8':6.5,'V: 3-5':4}
for cut,c,l in (('all',COL[0],'good fit in both views'),('|tan|<.5',COL[1],'and |tan| < 0.5')):
    z=q[(q.cut==cut)&q.cls.isin(mid)]; ax[2].plot(Vofv(z.cls.map(mid).to_numpy()/R,wB),z.per_trig,'o-',lw=1,ms=5,color=c,label=l)
ax[2].set_ylim(0,.85); ax[2].set_ylabel('tracks per own trigger of B, ≥ 25 ms'); ax[2].legend(loc='upper left')
for x in ax: x.set_xlabel('cathode voltage [V]'); x.set_xlim(80,720)
fig.tight_layout(); fig.savefig('fig_performance.png')
