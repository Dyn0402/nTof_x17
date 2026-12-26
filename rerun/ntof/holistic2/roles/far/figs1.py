"""figs1.py -- fig_arms_time.png, fig_far_image.png, fig_kink.png, fig_wallgroup.png from the tables of this folder."""
import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10.5,'axes.grid':True,'grid.alpha':.25,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'legend.frameon':False}); B,O,G,K='#2a6fbb','#d9741a','#3a8f5a','#555555'
z=pd.read_csv('zero.csv').set_index(['pair','sample']); Z0={'AC':14.22,'BD':-12.42}
f,ax=plt.subplots(1,2,figsize=(9.6,4.2),sharey=True); b=np.arange(-7,7.01,.35); x=(b[1:]+b[:-1])/2
for a,p in zip(ax,('AC','BD')):
    d=pd.read_parquet(f'cache/fl_{p}.parquet'); t=d.dw[(d.pmv0>60)&(d.pmv1>60)&(d.t_ns<74e6)]-Z0[p]; o=pd.read_parquet(f'cache/off_{p}.parquet'); h=np.histogram(t,b)[0]; a.step(x,h/h.sum(),where='mid',color=K,label='beam on, 25-74 ms, both plastics')
    for nm,q,c in((f'cosmic, higher hit in {p[0]}',o[o.up>4],B),(f'cosmic, higher hit in {p[1]}',o[o.up<-4],O)):
        h=np.histogram(q.z-z.zero[p,'all beam-off pairs'],b)[0]; a.errorbar(x,h/h.sum(),np.sqrt(np.maximum(h,1))/h.sum(),fmt='o',ms=3.5,color=c,label=f'{nm} ({h.sum()})')
    a.axvline(0,color=K,lw=.8); a.set_xlabel(f't({p[0]} wall) - t({p[1]} wall) - zero [ns]'); a.set_title(f'{p[0]} fires first  <-  arms {p[0]}-{p[1]}  ->  {p[1]} fires first',fontsize=10.5); a.set_ylim(0,.36); a.legend(fontsize=8.5,loc='upper center')
ax[0].set_ylabel('share of the pairs per 0.35 ns'); f.tight_layout(); f.savefig('fig_arms_time.png')
im=np.load('image.npz'); print({k:im[k].sum() for k in im.files})
L=pd.read_csv('live.csv'); e=np.r_[L.lo,74]; T=L.live_s.to_numpy(); m=(e[1:]+e[:-1])/2; f,ax=plt.subplots(1,3,figsize=(11,4),sharey=True)
for a,ch in zip(ax,'ACD'):
    d=pd.read_parquet(f'cache/base_{ch}.parquet',columns=['s','ms','own']); d=d[d.own]; o=pd.read_parquet(f'cache/off_trk_{ch}.parquet',columns=['s','cosmic']); o=o[o.cosmic]; own={'A':.74,'C':.78,'D':.77}[ch]
    for q,c,l in((d,K,'all'),(d[d.s.abs()>60],O,'miss > 60 mm')): h=np.histogram(q.ms,e)[0]; a.errorbar(m,h/T,h**.5/T,fmt='o',ms=4,color=c,label=l)
    n=len(o); r=(o.s.abs()>60).sum()/(633*300.6)*own; a.axhspan(r*.92,r*1.08,color=B,alpha=.5,label='cosmics, miss > 60 mm'); a.set_yscale('log'); a.set_title(f'arm {ch}'); a.set_xlabel('time after the flash [ms]'); y=(d.s.abs()<30); h=np.histogram(d.ms[y],e)[0]; q=np.exp(-m/29.14); s=(np.histogram(d.ms[d.s.abs()>60],e)[0]/T)[-4:].mean()-r; a.plot(m,q*s/q[-4:].mean()+r,color=G,lw=1.3,label='12B lifetime + cosmics')
ax[0].set_ylabel('own-trigger tracks per live second'); ax[0].legend(fontsize=8.5); f.tight_layout(); f.savefig('fig_far_rate.png')
k=pd.read_csv('kink2.csv'); f,ax=plt.subplots(figsize=(6.6,4.4))
for ch,c,mk in(('A',B,'o'),('C',O,'s')):
    q=k[(k.exit==ch)&(k.q!='0-1')]; ax.errorbar(q.ke,q.x_data,q.ex,fmt=mk,color=c,label=f'data, exit arm {ch}'); ax.plot(q.ke,q.x_sim,'--',color=c,label=f'Geant4 + muon resolution, {ch}')
ax.set_ylim(0,115); ax.set_xlabel('kinetic energy of the crossing electron (Geant4, same plastic-energy quarter) [MeV]'); ax.xaxis.label.set_size(9); ax.set_ylabel('angle between the two arms, 68 % [mrad]'); ax.legend(fontsize=8.5,loc='lower left'); f.tight_layout(); f.savefig('fig_kink.png')
w=pd.read_csv('wallcheck2.csv'); w=w[w.s=='100-400']; f,ax=plt.subplots(figsize=(6.6,4.4)); X=0
for ch,c in(('A',B),('C',O)):
    q=w[w.arm==ch]; xx=np.arange(3)+(-.08 if ch=='A' else .08); ax.errorbar(xx,q.capsule*100,(q.capsule*(1-q.capsule)/q.nD)**.5*100,fmt='o',color=c,label=f'arm {ch}')
ax.axhline(96,color=K,ls='--'); ax.text(2.35,90,'capsule tracks: 96 %',ha="right",fontsize=9); ax.set_xticks(range(3)); ax.set_xticklabels(['crossers,\nexit arm','crossers,\nentry arm','single tracks']); ax.set_ylim(0,100); ax.set_xlim(-.4,2.4); ax.set_ylabel('hit the wall group of a capsule track,\nnot of their own angle [%]'); ax.legend(loc='upper left'); f.tight_layout(); f.savefig('fig_wallgroup.png')
