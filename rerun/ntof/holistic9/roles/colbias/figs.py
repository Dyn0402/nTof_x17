import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
c=pd.read_csv('cols.csv'); g=pd.read_csv('g1_C.csv'); g=g[g.nreco>=15]; f,a=plt.subplots(1,2,figsize=(11,3.8)); q=c[(c.arm=='C')&c.x.between(-60,95)&(c.n>1000)]
a[0].axvspan(8,54,color='#ddd'); a[0].plot(q.x,-1e3*q.data/230.1,'o',label='12B electrons'); a[0].errorbar(q.x,q.mu,yerr=q.emu,fmt='s',mfc='none',label='beam-off muons'); a[0].set_ylabel('median angle shift [mrad]'); m=(g.lo+g.hi)/2
a[1].plot(m,g.data,'-',label='data'); a[1].errorbar(m,g.med,yerr=g.emed,fmt='o',label='digitised, reconstructed'); a[1].plot(m+.6,g.medtrue,'s',mfc='none',label='digitised, true'); a[1].set_ylabel('median miss - centre [mm]')
for b in a: b.legend(frameon=False); b.axhline(0,color='k',lw=.7); b.set_xlabel('x_local, chamber C [mm]')
f.tight_layout(); f.savefig('fig_hole_C.png',dpi=150)
