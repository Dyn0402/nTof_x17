"""figs.py -- fig_b4c.png, fig_478.png, fig_sili.png from the csv tables"""
import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10.5,'figure.figsize':(6.9,4.6),'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':160,'axes.edgecolor':'#777','xtick.color':'#555','ytick.color':'#555'})
R=pd.read_csv('ndisc2.csv'); f,a=plt.subplots()
a.axhspan(150,235,color='#9ec5e8',alpha=.6,lw=0); a.axhspan(290,425,color='#f3c39b',alpha=.6,lw=0); a.text(7.45,192,'only the capsule\nwrap is heavier',va='center',color='#2b5d8a'); a.text(7.45,357,'fast flux × cross\nsection × 1.97',va='center',color='#9a5414')
for ref,m,c,d in(('3Hew','o','#222',-.05),('prod','s','#888',.05)): r=R[R.ref==ref]; a.errorbar(r.cut+d,r.N_abs,r.eN,fmt=m,color=c,capsize=2,label={'3Hew':'capsule reference: same week','prod':'capsule reference: production runs'}[ref])
a.set(xlabel='Plastic energy cut [MeV]',ylabel='$^{12}$B decays per pulse, disc + frame',xlim=(3,9.1),ylim=(0,900)); a.legend(frameon=False,loc='upper left'); f.tight_layout(); f.savefig('fig_b4c.png'); plt.close(f)
S=pd.read_csv('f478.csv'); f,a=plt.subplots(); a.plot(S.E_eV,S.share_none,'o',color='#222',label='minus no target'); a.plot(S.E_eV,S.share,'s',color='#888',label='minus $^3$He'); E=np.geomspace(.01,200,200)
for o,c in((.42,'#c46a1b'),(1,'#5a93c6')): a.plot(E,o*(1-np.exp(-21.12*np.sqrt(.0253/E))),color=c,label=f'2.5 mm B$_4$C, {o:g} of the beam')
a.set(xscale='log',xlabel='Neutron energy [eV]',ylabel='Share of the beam absorbed by boron',ylim=(0,1.05)); a.legend(frameon=False,loc='center left',bbox_to_anchor=(0,.62)); f.tight_layout(); f.savefig('fig_478.png'); plt.close(f)
A=pd.read_csv('sabs.csv'); f,a=plt.subplots()
for p,m,c in(('2021','s','#888'),('2026','o','#222')): r=A[(A.per==p)&(A.n>20)]; a.errorbar(np.sqrt(r.lo*r.hi),r['meas/file'],r['meas/file']/np.sqrt(r.n),fmt=m,color=c,label={'2021':'flux run, 2021','2026':'our runs, 2026'}[p])
a.axhline(1,color='#c46a1b',lw=1.2); a.text(.05,.80,'flux file × $^6$Li(n,t)',color='#9a5414'); a.set(xscale='log',yscale='log',xlabel='Neutron energy from the time [MeV]',ylabel='Silicon counts / expectation (slow = 1)'); a.legend(frameon=False,loc='upper left'); f.tight_layout(); f.savefig('fig_sili.png')
