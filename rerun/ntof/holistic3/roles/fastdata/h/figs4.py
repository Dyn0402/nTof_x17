"""figs4.py -- fig_b4c.png: fast-neutron 12B against the cut, with and without the rear Al sheet in the acceptance"""
import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':160,'axes.edgecolor':'#777','xtick.color':'#555','ytick.color':'#555'})
F=pd.read_csv('h/final4.csv'); f,a=plt.subplots(figsize=(6.9,4.6)); c=np.array([3.3,4,5,6,7]); p=150.3; S=lambda s:np.array([float(v) for v in s.split()])
a.axhspan(p*.85,p*1.15,color='#9ec5e8',alpha=.6,lw=0); a.axhspan(1.97*p*.85,1.97*p*1.15,color='#f3c39b',alpha=.6,lw=0); a.text(7.4,p,'ratio 1',va='center',color='#2b5d8a'); a.text(7.4,1.97*p,'ratio 1.97',va='center',color='#9a5414')
for i,m,co,d,l in((1,'o','#222',0,'without the rear Al sheet (July geometry)'),(3,'D','#c46a1b',.09,"same, no-target gains of ref3"),(0,'^','#999',-.09,'with the sheet (superseded)')): a.errorbar(c+d,S(F.cuts[i]),S(F.errs[i]),fmt=m,color=co,capsize=2,ms=5,label=l)
a.set(xlim=(3,8.6),ylim=(0,760),xlabel='Plastic energy cut (MeV)',ylabel='$^{12}$B decays per pulse from fast neutrons'); a.legend(frameon=False,loc='upper left'); f.tight_layout(); f.savefig('fig_b4c.png')
