"""figs3.py -- fig_b4c.png (yield against cut, new predictions), fig_height.png (likelihood of the height from tracks; ratio against height), fig_478.png (share with the right gamma weight)"""
import numpy as np,pandas as pd,glob,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':160,'axes.edgecolor':'#777','xtick.color':'#555','ytick.color':'#555'})
F=pd.read_csv('f/final3.csv').set_index('height'); f,a=plt.subplots(figsize=(6.9,4.6)); c=[3.3,4,5,6,7]
for nm,m,co in(('y -45','o','#222'),('y -260','^','#999')):
    v=np.array([float(x) for x in F.loc[nm,'cuts'].split()]); e=np.array([42,47,61,85,152])*.927; e=e*(F.loc[nm,'fast']/F.loc['y -45','fast']); a.errorbar(np.array(c)+(.04 if nm!='y -45' else -.04),v,e,fmt=m,color=co,capsize=2,label=f'data, disc at y = {nm[2:]} mm')
p=150.3; a.axhspan(p*.85,p*1.15,color='#9ec5e8',alpha=.6,lw=0); a.axhspan(1.97*p*.85,1.97*p*1.15,color='#f3c39b',alpha=.6,lw=0); a.text(7.35,p,'EAR1 cross section\n× flux file (ratio 1)',va='center',color='#2b5d8a'); a.text(7.35,1.97*p,'ratio 1.97',va='center',color='#9a5414'); a.set(xlim=(3,9.2),ylim=(0,680),xlabel='Plastic energy cut (MeV)',ylabel='$^{12}$B decays per pulse from fast neutrons'); a.legend(frameon=False,loc='upper left'); f.tight_layout(); f.savefig('fig_b4c.png'); plt.close(f)
f,(a,b)=plt.subplots(1,2,figsize=(9.2,4.2)); tot=0
for arm,co in(('A','#2b6ca3'),('C','#c46a1b')):
    try: y,o=np.load(f'trk/scan_{arm}y.npy')
    except Exception: continue
    a.plot(y,o-o.min(),color=co,label=f'chamber {arm}'); tot=tot+o
a.plot(y,tot-tot.min(),color='#222',lw=2,label='both'); a.axvspan(-70,-20,color='#ccc',alpha=.5,lw=0); a.text(-82,14.2,'photo',ha='right',color='#666'); a.axhline(.5,color='#aaa',lw=.7); a.axhline(2,color='#aaa',lw=.7); a.set(ylim=(0,16),xlim=(-300,150),xlabel='Height of the source y (mm)',ylabel='$-\\Delta\\,\\ln L$'); a.legend(frameon=False,loc='lower left',bbox_to_anchor=(0,.1))
yy=[-15,-45,-100,-260]; R=F.loc[[f'y {v}' for v in yy]]; b.errorbar(yy,R.ratio,[R.ratio-R.lo68,R.hi68-R.ratio],fmt='o',color='#222',capsize=2,lw=2); b.errorbar(yy,R.ratio,[R.ratio-R.lo95,R.hi95-R.ratio],fmt='none',color='#222',lw=.8); b.axhline(1,color='#5a93c6'); b.axhline(1.97,color='#c46a1b'); b.set(ylim=(0,3),xlabel='Assumed height of the disc y (mm)',ylabel='Fast part, measured / predicted'); f.tight_layout(); f.savefig('fig_height.png'); plt.close(f)
S=pd.read_csv('f478.csv'); k=(.94/.56)/1.02; f,a=plt.subplots(figsize=(6.9,4.6)); a.plot(S.E_eV,S.share_none*k,'o',color='#222',label='minus no target'); a.plot(S.E_eV,S.share*k,'s',color='#888',label='minus $^3$He'); E=np.geomspace(.01,200,200); print(S.assign(new_none=S.share_none*k,new=S.share*k).round(2).to_string())
for o,co in((.74,'#c46a1b'),(1,'#5a93c6')): a.plot(E,o*(1-np.exp(-20.3*np.sqrt(.0253/E))),color=co,label=f'2.4 mm B$_4$C, {o:g} of the beam')
a.set(xscale='log',xlabel='Neutron energy (eV)',ylabel='Share of the beam absorbed by boron',ylim=(0,1.2)); a.legend(frameon=False,loc='lower left'); f.tight_layout(); f.savefig('fig_478.png')
