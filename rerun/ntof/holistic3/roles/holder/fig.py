"""fig.py: outline in the hall frame with the beam; thickness methods -> fig_holder.png"""
import json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
g=json.load(open('geom.json')); fig,ax=plt.subplots(1,2,figsize=(11,4.6),gridspec_kw=dict(width_ratios=[1.15,1])); A=ax[0]; t=np.linspace(0,2*np.pi,200)
for k,c,l in(('arm','#b9bec6','aluminium arm (under the plate)'),('plate','#55595f','carbon-fibre plate')): P=np.array(g[k]); A.fill(P[:,0],P[:,1],color=c,label=l,zorder=1)
o,d=np.array(g['opening']),np.array(g['disc']); A.fill(o[0]+g['Ro']*np.cos(t),o[1]+g['Ro']*np.sin(t),color='#e08a3c',label='opening, orange film at its rim',zorder=2); A.fill(d[0]+30.25*np.cos(t),d[1]+30.25*np.sin(t),color='#9db7c9',label='B4C disc, 60.5 mm',zorder=3)
w=g['washer']; A.fill(w[0]+10*np.cos(t),w[1]+10*np.sin(t),color='#d8dbe0',ec='k',lw=.5,zorder=4)
A.plot(22*np.cos(t),22*np.sin(t),'r-',lw=1.5,zorder=5,label='beam edge, 22 mm, if on the flange axis'); u=d/np.hypot(*d); c=d-u*31.6; A.plot(c[0]+22*np.cos(t),c[1]+22*np.sin(t),'r--',lw=1.2,zorder=5,label='beam edge needed for share 0.42')
A.set(aspect='equal',xlabel='hall x (mm)',ylabel='hall z (mm), chamber A at +z',xlim=(45,-85),ylim=(-118,85),title='Seen from above, 14 July 18:07'); A.legend(fontsize=7,loc='lower left')
B=ax[1]; T=[('Nov, front right',1.02,.12),('Nov, front left',.81,.3),('May, front left',.70,.12),('May, front right',.81,.12),('Feb, front edge',1.05,.15),('disc rim, Nov (2.5 nominal)',2.44,.15),('disc rim, May (2.5 nominal)',2.36,.15)]
for i,(l,v,e) in enumerate(T): B.errorbar(v,-i,xerr=e,fmt='o',color='#55595f' if i<5 else '#3b7ea1'); B.text(3.05,-i,l,va='center',fontsize=8)
B.axvspan(.75,1.15,color='#e08a3c',alpha=.25); B.axvline(2.5,color='#3b7ea1',ls=':'); B.set(xlabel='thickness (mm)',xlim=(0,5),yticks=[],title='Edge thickness from the photos'); fig.tight_layout(); fig.savefig('fig_holder.png',dpi=130)
